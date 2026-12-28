// One warp per (token, output row). Inputs are quant_act_tiles outputs.
#ifdef __CUDA_ARCH__
#define INLINE static __attribute__((device, always_inline)) inline
#else
#define INLINE static inline
#endif

INLINE int lane_dot(const unsigned char *p, const signed char *x, unsigned bits, unsigned lane) {
    int a, b;
    if (bits == 4) {
        a = p[lane] & 15;
        b = p[lane] >> 4;
    } else {
        unsigned pair = p[lane >> 2] >> ((lane & 3) * 2);
        a = pair & 1;
        b = (pair >> 1) & 1;
        for (unsigned plane = 1; plane < bits; ++plane) {
            pair = p[plane * 8 + (lane >> 2)] >> ((lane & 3) * 2);
            a |= (pair & 1) << plane;
            b |= ((pair >> 1) & 1) << plane;
        }
    }
    return a * x[2 * lane] + b * x[2 * lane + 1];
}

INLINE float half_scale(const unsigned char *p) {
    unsigned short h = p[0] | (p[1] << 8);
#ifdef __CUDA_ARCH__
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
#else
    _Float16 f;
    __builtin_memcpy(&f, &h, sizeof(h));
    return (float)f;
#endif
}

INLINE float e2m1_val(unsigned c) {
    unsigned m = c & 7u;
    float v = m <= 4u ? 0.5f * (float)m : (m == 5u ? 3.f : (m == 6u ? 4.f : 6.f));
    return (c & 8u) ? -v : v;
}

INLINE float e4m3_val(unsigned char b) {
    unsigned em = b & 0x7fu;
    if (em == 0x7fu) return 0.f / 0.f;
    unsigned e = em >> 3, m = em & 7u;
    float v = e ? (float)(8u + m) * (e >= 7u ? (float)(1u << (e - 7u)) : 1.f / (float)(1u << (7u - e))) * 0.125f
                : (float)m * (1.f / 512.f);
    return (b & 0x80u) ? -v : v;
}

INLINE void projection_row(const unsigned char *w, const signed char *x,
                           const float *xs, const float *bias, float *y,
                           unsigned bits, unsigned rows, unsigned groups,
                           unsigned row, unsigned token, unsigned lane) {
    unsigned local = row & 63;
    float sum = 0;
    if (bits == 7) {
        for (unsigned g = 0; g < groups; ++g) {
            unsigned i = token * groups + g;
            unsigned long long tile = (row / 64) * groups + g;
            const unsigned char *base = w + tile * 2432ULL;
            const unsigned char *p = base + local * 32;
            const unsigned char *ms_ptr = base + 2048 + local * 4;
#ifdef __CUDA_ARCH__
            float fdot = e4m3_val(ms_ptr[lane >> 3]) *
                (e2m1_val(p[lane] & 15u) * (float)x[64 * i + 2 * lane] +
                 e2m1_val(p[lane] >> 4)  * (float)x[64 * i + 2 * lane + 1]);
            for (unsigned step = 16; step; step >>= 1) {
                float other;
                asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;"
                    : "=f"(other) : "f"(fdot), "r"(step));
                fdot += other;
            }
#else
            float fdot = 0.f;
            for (unsigned j = 0; j < 32; ++j)
                fdot += e4m3_val(ms_ptr[j >> 3]) *
                    (e2m1_val(p[j] & 15u) * (float)x[64 * i + 2 * j] +
                     e2m1_val(p[j] >> 4)  * (float)x[64 * i + 2 * j + 1]);
#endif
            if (!lane) {
                float s2;
                __builtin_memcpy(&s2, base + 2304 + (local >> 2) * 4, sizeof(s2));
                sum += s2 * fdot * xs[i];
            }
        }
        if (!lane) y[token * rows + row] = sum;
        return;
    }
    unsigned payload = 512 * bits;
    for (unsigned g = 0; g < groups; ++g) {
        unsigned i = token * groups + g;
        unsigned long long tile = (row / 64) * groups + g;
        const unsigned char *base = w + tile * (payload + 128);
        const unsigned char *p = base + local * (8 * bits);
#ifdef __CUDA_ARCH__
        int dot = lane_dot(p, x + 64 * i, bits, lane);
        for (unsigned step = 16; step; step >>= 1) {
            int other;
            asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;"
                : "=r"(other) : "r"(dot), "r"(step));
            dot += other;
        }
#else
        int dot = 0;
        for (unsigned j = 0; j < 32; ++j) dot += lane_dot(p, x + 64 * i, bits, j);
#endif
        if (!lane) sum += half_scale(base + payload + 2 * local) * (dot * xs[i] + bias[i]);
    }
    if (!lane) y[token * rows + row] = sum;
}

// Each hit selects one expert and one already quantized activation row.
// The host must validate the entire descriptor list before dispatch.
INLINE int grouped_projection_row(const unsigned char *w, const signed char *x,
        const float *xs, const float *bias, float *y, const unsigned *routes,
        unsigned bits, unsigned rows, unsigned groups, unsigned inputs, unsigned experts,
        unsigned hits, unsigned long long pitch, unsigned long long bytes,
        unsigned row, unsigned hit, unsigned lane) {
    if (!w || !x || !xs || !bias || !y || !routes || row >= rows || hit >= hits || lane >= 32 ||
        rows > 65536 || !groups || groups > 1024 || !inputs || inputs > 65535 ||
        !experts || experts > 1024 || hits > 65535 ||
        (bits != 2 && bits != 3 && bits != 4 && bits != 7 && bits != 8)) return 0;
    unsigned long long tile_bytes = (bits == 7) ? 2432ULL : (512ULL * bits + 128ULL);
    unsigned long long size = ((rows + 63) / 64) * groups * tile_bytes;
    // Validate the last expert's end without wrapping the pitch product.
    if (pitch < size || bytes < size ||
        (experts > 1 && pitch > (bytes - size) / (experts - 1))) return 0;
    unsigned expert = routes[2 * hit], input = routes[2 * hit + 1];
    if (expert >= experts || input >= inputs) return 0;
    unsigned long long i = (unsigned long long)input * groups;
    projection_row(w + expert * pitch, x + 64 * i, xs + i, bias + i,
                   y + (unsigned long long)hit * rows, bits, rows, groups, row, 0, lane);
    return 1;
}

#ifdef __CUDA_ARCH__
extern "C" __attribute__((global)) void linfer_projection(
        const unsigned char *w, const signed char *x, const float *xs,
        const float *bias, float *y, unsigned bits, unsigned rows,
        unsigned groups, unsigned tokens) {
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    unsigned row = 4 * __nvvm_read_ptx_sreg_ctaid_x() + tid / 32;
    unsigned token = __nvvm_read_ptx_sreg_ctaid_y();
    if (__nvvm_read_ptx_sreg_ntid_x() != 128 || row >= rows || token >= tokens ||
        rows > 300000 || tokens > 4096 || groups > 1024 || !groups ||
        (bits != 2 && bits != 3 && bits != 4 && bits != 7 && bits != 8)) return;
    projection_row(w, x, xs, bias, y, bits, rows, groups, row, token, tid & 31);
}

extern "C" __attribute__((global)) void linfer_grouped_projection(
        const unsigned char *w, const signed char *x, const float *xs,
        const float *bias, float *y, const unsigned *routes, unsigned bits,
        unsigned rows, unsigned groups, unsigned inputs, unsigned experts,
        unsigned hits, unsigned long long pitch, unsigned long long bytes) {
    if (__nvvm_read_ptx_sreg_ntid_x() != 128 || __nvvm_read_ptx_sreg_ntid_y() != 1 ||
        __nvvm_read_ptx_sreg_ntid_z() != 1 || __nvvm_read_ptx_sreg_ctaid_z() != 0 ||
        __nvvm_read_ptx_sreg_ctaid_x() >= 16384) return;
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    unsigned row = 4 * __nvvm_read_ptx_sreg_ctaid_x() + tid / 32;
    grouped_projection_row(w, x, xs, bias, y, routes, bits, rows, groups, inputs, experts,
                           hits, pitch, bytes, row, __nvvm_read_ptx_sreg_ctaid_y(), tid & 31);
}
#endif
#undef INLINE
