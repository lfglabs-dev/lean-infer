#define _GNU_SOURCE
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LINFER_ENABLE_ANE 1
#include "../c/linfer_backend.h"
#include "../c/linfer_backend_amx.h"
#include "../c/linfer_backend_ane.h"
#include "../c/linfer_backend_gpu.h"

static void scalar_supertile_ref(uint32_t bits, uint32_t m_tokens, uint32_t row_count,
                                 const uint8_t *tile_ptr, const int8_t *xq_col,
                                 const float *xs_col, const float *bias_col, float *y_ref) {
    uint32_t gb = 8u * bits, pb = 64u * gb;
    const uint8_t *sc_ptr = tile_ptr + pb;
    uint8_t wu[64];
    for (uint32_t r = 0u; r < row_count; ++r) {
        linfer_amx_unpack64(tile_ptr + (size_t)r * gb, bits, wu);
        uint16_t sh;
        memcpy(&sh, sc_ptr + (size_t)r * 2u, 2u);
        float ws = linfer_amx_fp16_to_f32(sh);
        for (uint32_t m = 0u; m < m_tokens; ++m) {
            int32_t dot = 0;
            for (uint32_t k = 0u; k < 64u; ++k) dot += (int32_t)wu[k] * (int32_t)xq_col[(size_t)m * 64u + k];
            y_ref[(size_t)m * row_count + r] += ws * ((float)dot * xs_col[m] + bias_col[m]);
        }
    }
}

int main(void) {
    /* 1. Verify AMX/I8MM 2-bit (HQ2_HAD), 3-bit (HQ3_HAD), and 4-bit (HQ4_TILE) parity. */
    const uint32_t fmts[3] = { 2u, 3u, 4u };
    const uint32_t M = 8u, R = 64u;
    int8_t xq[8 * 64];
    float xs[8], bias[8];
    for (uint32_t m = 0u; m < M; ++m) {
        xs[m] = 0.03125f * (float)(m + 1u);
        bias[m] = -0.25f * (float)m;
        for (uint32_t k = 0u; k < 64u; ++k) xq[m * 64u + k] = (int8_t)(((int)(m * 13u + k * 7u) % 31) - 15);
    }
    for (uint32_t fi = 0u; fi < 3u; ++fi) {
        uint32_t bits = fmts[fi];
        size_t tbytes = 64u * 8u * bits + 128u;
        uint8_t *tile = calloc(1u, tbytes);
        assert(tile);
        for (size_t i = 0; i < 64u * 8u * bits; ++i) tile[i] = (uint8_t)(i * 37u + bits * 11u);
        for (uint32_t r = 0u; r < 64u; ++r) {
            uint16_t one = 0x3c00u; /* 1.0f */
            memcpy(tile + 64u * 8u * bits + r * 2u, &one, 2u);
        }
        float y_amx[8 * 64] = {0}, y_ref[8 * 64] = {0};
        linfer_amx_gemm_supertile(bits, M, R, R, tile, xq, 64u, xs, bias, 1u, y_amx);
        scalar_supertile_ref(bits, M, R, tile, xq, xs, bias, y_ref);
        for (uint32_t i = 0u; i < M * R; ++i)
            assert(fabsf(y_amx[i] - y_ref[i]) <= 1e-5f * (1.f + fabsf(y_ref[i])));
        free(tile);
    }

    /* 2. Verify P-core detection API returns cleanly (0 = hetero, 1 = homogeneous). */
    uint64_t pmask = 0ULL;
    uint32_t np = 0u;
    int prc = linfer_detect_pcore_mask(&pmask, &np);
    assert(prc == 0 || prc == 1);

    /* 3. Verify ANE FP16 power-of-two prescaling guard & chunked prefill routing. */
    float x_small[4] = { -1.5f, 100.f, 32768.f, 0.f };
    float x_large[4] = { -1.5f, 70000.f, 10.f, 0.f };
    assert(linfer_ane_prescale_shift(x_small, 4u) == 0u);
    assert(linfer_ane_prescale_shift(x_large, 4u) == 2u);
    assert(!linfer_ane_chunk_eligible(1u));
    assert(linfer_ane_chunk_eligible(16u));
    assert(linfer_ane_chunk_eligible(32u));
    assert(linfer_ane_chunk_eligible(64u));
    assert(!linfer_ane_chunk_eligible(24u));

    /* 4. Verify Metal/Vulkan unified-memory dense eligibility. */
    LinferGpuUnifiedSpec gspec = { 1u, 32u, 64u, 64u, 16384u };
    assert(linfer_gpu_unified_dense_eligible(&gspec, 2048u, 2048u, 2u));
    assert(!linfer_gpu_unified_dense_eligible(&gspec, 2048u, 2048u, 0u));

    puts("apple_silicon PASS amx_i8mm=2,3,4bit ane_prescale=ok gpu_unified=ok");
    return 0;
}
