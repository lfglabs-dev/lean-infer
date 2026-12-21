#ifndef LINFER_BRIDGE_H
#define LINFER_BRIDGE_H
#include <stdint.h>
#include <stddef.h>

/* Private AF_UNIX SOCK_SEQPACKET protocol. Both peers are little-endian LP64. */
enum { BR_OPEN = 1, BR_PROBE, BR_ALLOC, BR_FREE, BR_STEP, BR_CLOSE };
enum { BR_SLOTS = 32, BR_CTRL = 4096, BR_VECTOR = 65536 * 4,
       BR_EXTRA = BR_CTRL + 2 * BR_VECTOR, BR_LIMIT = 1920 * 1024 * 1024 + BR_EXTRA,
       CDSP_DOMAIN_ID = 3 };
typedef struct {
    uint32_t op, slot, bytes;
    int32_t rc;
    uint64_t handle;
    uint32_t probe[8];
    char uri[512];
} BridgeMsg;

typedef struct {
    uint32_t magic, cmd, seq, done_seq, fmt, rows, cols, had_block;
    uint32_t w_off, x_off, y_off, rc;
    uint64_t ticks;
    uint32_t pad[2];
} DoorbellState;
typedef struct {
    uint32_t gu_off, dn_off;
    uint16_t x_row, y_row, mb, pad;
} MoePairDesc;
typedef struct {
    uint32_t slot, bytes;
    uint64_t dsp_va;
} BankMapDesc;
_Static_assert(sizeof(DoorbellState) == 64, "doorbell ABI");
_Static_assert(sizeof(MoePairDesc) == 16, "moe pair ABI");
_Static_assert(sizeof(BankMapDesc) == 16, "bank map ABI");
_Static_assert(sizeof(BridgeMsg) == 568, "bridge ABI");

typedef struct { void *pv; size_t nLen; } cdsp_buf;
typedef union { cdsp_buf buf; uint32_t h; uint64_t h64; } cdsp_arg;
typedef int (*cdsp_invoke_fn)(uint64_t, uint32_t, cdsp_arg *);
typedef int (*cdsp_mem_map_fn)(int, int, int, uint64_t, size_t, uint64_t *);
typedef int (*cdsp_mem_unmap_fn)(int, uint64_t, size_t);
typedef int (*fastrpc_mmap_fn)(int, int, void *, int, size_t, int);
typedef int (*fastrpc_munmap_fn)(int, int, void *, size_t);

/* Method 3: register (bytes > 0) or unregister (bytes == 0) a persistently mapped
   CDSP VA bank slot so per-invoke FastRPC calls never marshal weight storage. */
static inline int bridge_register_bank(cdsp_invoke_fn invoke, uint64_t handle,
                                       uint32_t slot, uint64_t dsp_va, uint32_t bytes) {
    BankMapDesc desc = { slot, bytes, dsp_va };
    cdsp_arg args[1];
    args[0].buf = (cdsp_buf){ &desc, sizeof(desc) };
    return invoke(handle, 0x03010000u, args);
}

/* Method 4: persistent-VA fast step transmitting only the 64 B DoorbellState and
   the active x_win/y_win strips (<= 256 KiB each), never the 1.4 GiB weight bank. */
static inline int bridge_step_mapped(cdsp_invoke_fn invoke, uint64_t handle,
                                     uint32_t slot, uint8_t *base, uint32_t bytes) {
    DoorbellState *db = (DoorbellState *)base;
    uint8_t *x_win = base + bytes - 2u * BR_VECTOR;
    uint8_t *y_win = base + bytes - BR_VECTOR;
    size_t x_len = BR_VECTOR, y_len = BR_VECTOR;
    if (db->cmd == 1u || db->cmd == 2u) {
        uint64_t m = (db->cmd == 2u) ? (uint64_t)db->pad[0] : 1u;
        uint64_t xb = m * (uint64_t)db->cols * 4u;
        uint64_t yb = m * (uint64_t)db->rows * 4u;
        if (xb > 0u && xb <= BR_VECTOR) x_len = (size_t)xb;
        if (yb > 0u && yb <= BR_VECTOR) y_len = (size_t)yb;
    } else if (db->cmd == 3u) {
        uint64_t yb = (uint64_t)db->pad[1] * (uint64_t)db->rows * 4u;
        if (yb > 0u && yb <= BR_VECTOR) y_len = (size_t)yb;
    }
    uint32_t meta[2] = { slot, 0u };
    cdsp_arg args[5];
    args[0].buf = (cdsp_buf){ base, sizeof(DoorbellState) };
    args[1].buf = (cdsp_buf){ x_win, x_len };
    args[2].buf = (cdsp_buf){ meta, sizeof(meta) };
    args[3].buf = (cdsp_buf){ base, sizeof(DoorbellState) };
    args[4].buf = (cdsp_buf){ y_win, y_len };
    return invoke(handle, 0x04030200u, args);
}

/* Fallback Method 2: return the changed control slot and output strip as explicit
   FastRPC outputs when persistent CDSP VA mapping is unavailable. */
static inline int bridge_step(cdsp_invoke_fn invoke, uint64_t handle,
                              uint8_t *base, uint32_t bytes) {
    cdsp_arg args[4];
    args[0].buf = (cdsp_buf){base, sizeof(DoorbellState)};
    args[1].buf = (cdsp_buf){base + BR_CTRL, bytes - BR_CTRL};
    args[2].buf = args[0].buf;
    args[3].buf = (cdsp_buf){base + bytes - BR_VECTOR, BR_VECTOR};
    return invoke(handle, 0x02020200u, args);
}
#endif
