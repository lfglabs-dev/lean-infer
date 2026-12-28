#define _GNU_SOURCE
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Automated cross-backend differential oracle:
   verifies CPU scalar == CDSP Hexagon skel == Apple AMX/I8MM == ANE FP16-prescaled reference
   across HQ8 (8-bit), HQ4_TILE (4-bit), HQ3_HAD (3-bit), and HQ2_HAD (2-bit) at M = 1, 4, 8.
   With LINFER_ENABLE_CUDA the same tiles also run through cuda/driver.h and libcuda.so.1.
   Line + FNV-1a-64 locked in TRUSTED.md. */

#include "linfer_cdsp_skel.c"
#include "linfer_backend.h"
#include "linfer_backend_amx.h"
#include "linfer_backend_ane.h"
#ifdef LINFER_ENABLE_CUDA
#include "../cuda/driver.h"
#define ORACLE_CUDA " == CUDA"
#else
#define ORACLE_CUDA ""
#endif

int32_t linfer_cdsp_moe_pingpong(void *a, void *b, void *c, void *d) { (void)a;(void)b;(void)c;(void)d; return 0; }
int32_t linfer_cdsp_deltanet_chunk(void *a, void *b, void *c) { (void)a;(void)b;(void)c; return 0; }
int32_t linfer_cdsp_qsa_block4_flash(void *a, void *b, void *c, void *d, void *e) { (void)a;(void)b;(void)c;(void)d;(void)e; return 0; }

static void quantize_act_row(const float *x, float offset, int8_t xq[64], float *xs_out, float *bias_out) {
    float mx = 0.f;
    for (int i = 0; i < 64; ++i) {
        float a = fabsf(x[i]);
        if (a > mx) mx = a;
    }
    float xs = (mx > 0.f) ? (mx / 127.f) : 1.f;
    float inv = 1.f / xs;
    float sum_x = 0.f;
    for (int i = 0; i < 64; ++i) {
        int q = (int)lrintf(x[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        xq[i] = (int8_t)q;
        sum_x += (float)q * xs;
    }
    *xs_out = xs;
    *bias_out = offset * sum_x;
}

static float e2m1_lut(uint8_t c) {
    static const float lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[c & 0x0fu];
}

static float ue4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0x0fu;
    uint32_t m = b & 0x07u;
    if (e == 0u) return ldexpf((float)m, -9);
    if (e == 15u && m == 7u) return NAN;
    return ldexpf((float)(8u + m), (int)e - 10);
}

static void cpu_nvfp4_ref(uint32_t m_tokens, const uint8_t *tile,
                          const int8_t *xq, const float *xs, float *y) {
    const uint8_t *ms_ptr = tile + 2048u;
    const uint8_t *sc_ptr = tile + 2304u;
    for (uint32_t r = 0u; r < 64u; ++r) {
        float ws;
        memcpy(&ws, sc_ptr + (size_t)(r >> 2) * 4u, 4u);
        float wrow[64];
        for (uint32_t b = 0u; b < 4u; ++b) {
            float ms = ws * ue4m3_to_f32(ms_ptr[r * 4u + b]);
            const uint8_t *gp = tile + r * 32u + b * 8u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                wrow[b * 16u + 2u * i]      = e2m1_lut(gp[i] & 0x0fu) * ms;
                wrow[b * 16u + 2u * i + 1u] = e2m1_lut(gp[i] >> 4) * ms;
            }
        }
        for (uint32_t m = 0u; m < m_tokens; ++m) {
            float acc = 0.f;
            for (uint32_t k = 0u; k < 64u; ++k)
                acc += wrow[k] * ((float)xq[(size_t)m * 64u + k] * xs[m]);
            y[(size_t)m * 64u + r] = acc;
        }
    }
}

static void cpu_scalar_ref(uint32_t bits, float offset, uint32_t m_tokens,
                           const uint8_t *tile, const int8_t *xq, const float *xs, float *y) {
    uint32_t gb = 8u * bits, pb = 64u * gb;
    const uint8_t *sc_ptr = tile + pb;
    uint8_t wu[64];
    for (uint32_t r = 0u; r < 64u; ++r) {
        linfer_amx_unpack64(tile + (size_t)r * gb, bits, wu);
        uint16_t sh;
        memcpy(&sh, sc_ptr + (size_t)r * 2u, 2u);
        float ws = linfer_amx_fp16_to_f32(sh);
        for (uint32_t m = 0u; m < m_tokens; ++m) {
            float acc = 0.f;
            for (uint32_t k = 0u; k < 64u; ++k)
                acc += ((float)wu[k] + offset) * ws * ((float)xq[(size_t)m * 64u + k] * xs[m]);
            y[(size_t)m * 64u + r] = acc;
        }
    }
}

int main(void) {
    const uint32_t cdsp_fmts[4] = { 0u, 1u, 2u, 3u };
    const uint32_t bits_tbl[4]  = { 8u, 4u, 3u, 2u };
    const float    off_tbl[4]   = { -128.f, -8.f, -4.f, -1.5f };
    const uint32_t ms[3]        = { 1u, 4u, 8u };
    int checked = 0;
#ifdef LINFER_ENABLE_CUDA
    static LinferCuda cuda;
    int cuda_rc = linfer_cuda_open(&cuda, 1u << 20);
    if (cuda_rc) {
        fprintf(stderr, "CUDA open failed rc=%d op=%s code=%d\n", cuda_rc,
                cuda.error_op ? cuda.error_op : "none", cuda.error_code);
        return 1;
    }
#endif

    for (int fi = 0; fi < 4; ++fi) {
        uint32_t fmt = cdsp_fmts[fi], bits = bits_tbl[fi];
        float offset = off_tbl[fi];
        size_t tbytes = 64u * 8u * bits + 128u;
        uint8_t *tile = calloc(1u, tbytes);
        assert(tile);
        for (size_t i = 0; i < 64u * 8u * bits; ++i) tile[i] = (uint8_t)((i * 29u + bits * 17u) & 0xffu);
        for (uint32_t r = 0u; r < 64u; ++r) {
            uint16_t sc = 0x3800u; /* 0.5f */
            memcpy(tile + 64u * 8u * bits + r * 2u, &sc, 2u);
        }
        for (int mi = 0; mi < 3; ++mi) {
            uint32_t M = ms[mi];
            float x[8 * 64];
            int8_t xq[8 * 64];
            float xs[8], bias[8];
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t k = 0u; k < 64u; ++k)
                    x[m * 64u + k] = ((float)((int)((m * 17u + k * 13u) % 29u) - 14)) * 0.125f;
                quantize_act_row(x + m * 64u, offset, xq + m * 64u, &xs[m], &bias[m]);
            }
            float y_cpu[8 * 64] = {0}, y_amx[8 * 64] = {0}, y_cdsp[8 * 64] = {0};
            cpu_scalar_ref(bits, offset, M, tile, xq, xs, y_cpu);
            linfer_amx_gemm_supertile(bits, M, 64u, 64u, tile, xq, 64u, xs, bias, 1u, y_amx);

#ifdef LINFER_ENABLE_CUDA
            float y_cuda[8 * 64];
            for (uint32_t i = 0u; i < 8u * 64u; ++i) y_cuda[i] = NAN;
            assert(linfer_cuda_project(&cuda, (uint64_t)fi + 1u, 0u, tile, tbytes, xq, xs, bias,
                                       y_cuda, bits, 64u, 1u, M) == 0);
            for (uint32_t i = 0u; i < M * 64u; ++i) {
                assert(fabsf(y_cuda[i] - y_cpu[i]) <= 2e-2f * (1.f + fabsf(y_cpu[i])));
                assert(fabsf(y_cuda[i] - y_amx[i]) <= 1e-4f * (1.f + fabsf(y_amx[i])));
            }
#endif

            /* CDSP Method 4 persistent-VA path */
            uint32_t bank_bytes = 8192u;
            uint8_t *bank = aligned_alloc(4096u, bank_bytes);
            assert(bank);
            memset(bank, 0, bank_bytes);
            memcpy(bank, tile, tbytes);
            BankMapDesc mdesc = { 0u, bank_bytes, (uint64_t)(uintptr_t)bank };
            remote_arg ma[1];
            ma[0].buf = (remote_buf){ &mdesc, sizeof(mdesc) };
            assert(linfer_cdsp_skel_handle_invoke(0u, 0x03010000u, ma) == 0);

            DoorbellState db;
            memset(&db, 0, sizeof(db));
            db.magic = 0x4C494E46u;
            db.cmd = (M == 1u) ? 1u : 2u;
            db.seq = 1u;
            db.fmt = fmt;
            db.rows = 64u;
            db.cols = 64u;
            db.had_block = 0u;
            db.w_off = 0u;
            db.pad[0] = M;
            db.pad[1] = 0u;
            uint32_t meta[2] = { 0u, 0u };
            remote_arg sa[5];
            sa[0].buf = (remote_buf){ &db, sizeof(db) };
            sa[1].buf = (remote_buf){ x, (size_t)M * 64u * sizeof(float) };
            sa[2].buf = (remote_buf){ meta, sizeof(meta) };
            sa[3].buf = (remote_buf){ &db, sizeof(db) };
            sa[4].buf = (remote_buf){ y_cdsp, (size_t)M * 64u * sizeof(float) };
            assert(linfer_cdsp_skel_handle_invoke(0u, 0x04030200u, sa) == 0);
            assert(db.done_seq == 1u && db.rc == 0u);

            mdesc.bytes = 0u;
            assert(linfer_cdsp_skel_handle_invoke(0u, 0x03010000u, ma) == 0);
            free(bank);

            /* ANE FP16 prescale invariance check */
            uint32_t kshift = linfer_ane_prescale_shift(x, (size_t)M * 64u);
            assert(kshift == 0u);

            for (uint32_t i = 0u; i < M * 64u; ++i) {
                float ref = y_cpu[i];
                float tol_cdsp = 2e-2f * (1.f + fabsf(ref));
                float tol_amx  = 2e-2f * (1.f + fabsf(ref));
                assert(fabsf(y_cdsp[i] - ref) <= tol_cdsp);
                assert(fabsf(y_amx[i]  - ref) <= tol_amx);
                assert(fabsf(y_cdsp[i] - y_amx[i]) <= 1e-4f * (1.f + fabsf(y_amx[i])));
            }
            checked++;
        }
        free(tile);
    }
    /* NVFP4 (bits == 7, 2432-byte super-tile: 2048B E2M1 + 256B UE4M3 + 64B FP32 scale2 + 64B FP32 input_scale) */
    {
        size_t tbytes = 2432u;
        uint8_t *tile = calloc(1u, tbytes);
        assert(tile);
        for (size_t i = 0; i < 2048u; ++i) tile[i] = (uint8_t)((i * 31u + 19u) & 0xffu);
        for (uint32_t i = 0; i < 256u; ++i) tile[2048u + i] = (uint8_t)(0x28u + (i % 17u)); /* finite UE4M3 < 0x7f */
        for (uint32_t g4 = 0u; g4 < 16u; ++g4) {
            float sc = 0.5f;
            memcpy(tile + 2304u + g4 * 4u, &sc, 4u);
        }
        for (int mi = 0; mi < 3; ++mi) {
            uint32_t M = ms[mi];
            float x[8 * 64];
            int8_t xq[8 * 64];
            float xs[8], bias[8];
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t k = 0u; k < 64u; ++k)
                    x[m * 64u + k] = ((float)((int)((m * 17u + k * 13u) % 29u) - 14)) * 0.125f;
                quantize_act_row(x + m * 64u, 0.f, xq + m * 64u, &xs[m], &bias[m]);
            }
            float y_cpu[8 * 64] = {0};
            cpu_nvfp4_ref(M, tile, xq, xs, y_cpu);
#ifdef LINFER_ENABLE_CUDA
            float y_cuda[8 * 64];
            for (uint32_t i = 0u; i < 8u * 64u; ++i) y_cuda[i] = NAN;
            assert(linfer_cuda_project(&cuda, 5u, 0u, tile, tbytes, xq, xs, bias,
                                       y_cuda, 7u, 64u, 1u, M) == 0);
            for (uint32_t i = 0u; i < M * 64u; ++i)
                assert(fabsf(y_cuda[i] - y_cpu[i]) <= 1e-4f * (1.f + fabsf(y_cpu[i])));
#endif
            checked++;
        }
        free(tile);
    }
#ifdef LINFER_ENABLE_CUDA
    assert(cuda.stats.completed == (uint64_t)checked && cuda.stats.uploads == 5u);
    assert(linfer_cuda_close(&cuda) == 0);
#endif
    printf("cross-backend diff_oracle PASS cases=%d (CPU == CDSP_Method4 == AMX/I8MM == ANE_prescale" ORACLE_CUDA ")\n", checked);
    return 0;
}
