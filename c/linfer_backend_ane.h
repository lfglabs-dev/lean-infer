#ifndef LINFER_BACKEND_ANE_H
#define LINFER_BACKEND_ANE_H

#include "linfer_backend.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Opt-in Apple ANE Linux /dev/accel/accel* C ioctl plugin (-DLINFER_ENABLE_ANE, zero Go subprocess).
   Status: device probe only. No kernel is loaded or run (gemm == NULL), so dispatch skips this plugin.
   The load and exec structs follow the ABI v3 (H16/H17) calls in aurora-silicon/vane
   uapi/drm/ane_accel.h. H14 (M2) uses ABI v2, whose separate BO_INIT, PROG_LOAD, PROC_CREATE and
   EXEC calls are not declared here; the probe only recognises its version number.
   Line + FNV-1a-64 locked in TRUSTED.md. */

enum {
    LINFER_ANE_ABI_V2      = 2u,
    LINFER_ANE_ABI_V3      = 3u,
    LINFER_ANE_CHIP_H14    = 14u,
    LINFER_ANE_CHIP_H16    = 16u,
    LINFER_ANE_CHIP_H17    = 17u,
    LINFER_ANE_MAX_SURF    = 4u,
    LINFER_ANE_CMD_CAPS    = 0x00u,
    LINFER_ANE_CMD_LOAD    = 0x07u,
    LINFER_ANE_CMD_EXEC    = 0x08u,
    LINFER_ANE_HWX_BUDGET  = 2u * 1024u * 1024u
};

typedef struct {
    uint32_t flags, size, abi_version, chip_family;
    uint32_t section_size, bind_size, exec_io_size, pad;
} LinferAneGetCaps;

typedef struct {
    uint32_t kind, size;
    uint64_t data_ptr;
} LinferAneSection;

typedef struct {
    uint64_t hwx_ptr, hwx_size, sections_ptr;
    uint32_t section_count, flags, surface_count, pad;
    uint64_t surface_size[LINFER_ANE_MAX_SURF];
    uint32_t surface_direction[LINFER_ANE_MAX_SURF];
} LinferAneH16Load;

typedef struct {
    uint64_t ptr, size;
} LinferAneH16Buffer;

typedef struct {
    uint64_t buffers_ptr;
    uint32_t count, flags;
} LinferAneH16Exec;

_Static_assert(sizeof(LinferAneGetCaps) == 32, "drm_ane_get_caps ABI");
_Static_assert(sizeof(LinferAneSection) == 16, "drm_ane_h16_section ABI");
_Static_assert(sizeof(LinferAneH16Load) == 88, "drm_ane_h16_load ABI");
_Static_assert(sizeof(LinferAneH16Buffer) == 16, "drm_ane_h16_buffer ABI");
_Static_assert(sizeof(LinferAneH16Exec) == 16, "drm_ane_h16_exec ABI");

/* FP16 power-of-two prescaling guard matching LeanInfer.Ane.computePrescaleShift:
   returns smallest k >= 0 such that max_abs / 2^k <= 32768.0f (zero mantissa rounding). */
static inline uint32_t linfer_ane_prescale_shift(const float *x, size_t n) {
    float mx = 0.f;
    for (size_t i = 0; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > mx) mx = a;
    }
    uint32_t k = 0u;
    while (mx > 32768.f && k < 32u) {
        mx *= 0.5f;
        k++;
    }
    return k;
}

static inline int linfer_ane_chunk_eligible(uint32_t m_tokens) {
    return m_tokens >= 16u && m_tokens <= 64u && (m_tokens & 15u) == 0u;
}

#if defined(__linux__) && defined(LINFER_ENABLE_ANE)
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define LINFER_ANE_DRM_IOC(dir, nr, sz) \
    (((unsigned long)(dir) << 30) | ((unsigned long)(sz) << 16) | ((unsigned long)'d' << 8) | (0x40ul + (nr)))

static int linfer_ane_probe_device(const char *dev_path, LinferAneGetCaps *out_caps) {
    if (!dev_path || dev_path[0] != '/' || !out_caps) return -1;
    int fd = open(dev_path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return -1;
    memset(out_caps, 0, sizeof(*out_caps));
    out_caps->size = sizeof(*out_caps);
    unsigned long req = LINFER_ANE_DRM_IOC(3u, LINFER_ANE_CMD_CAPS, sizeof(*out_caps));
    int rc = ioctl(fd, req, out_caps);
    close(fd);
    if (rc < 0) return -1;
    if (out_caps->abi_version != LINFER_ANE_ABI_V2 && out_caps->abi_version != LINFER_ANE_ABI_V3)
        return -1;
    return 0;
}
#endif

static int linfer_ane_plugin_available(void) {
#if defined(__linux__) && defined(LINFER_ENABLE_ANE)
    const char *env = getenv("LINFER_ANE_DEV");
    if (!env || env[0] != '/') return 0;
    LinferAneGetCaps caps;
    return linfer_ane_probe_device(env, &caps) == 0;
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
