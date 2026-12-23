#ifndef LINFER_VULKAN_PAGER_H
#define LINFER_VULKAN_PAGER_H
// Direct reads (io_uring) and the least-recently-used cache of experts that they fill.
#include <errno.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

enum { VRING_READS = 1024, VDRAIN_MS = 5000 };
typedef struct {
    int fd, inflight, queued, dead, stuck; char err[96]; // first error; no further read is started. dead: the kernel refuses calls; stuck: and it kept reads that never finished
    void *map; size_t map_size, sqe_size; struct io_uring_sqe *sqe; struct io_uring_cqe *cqe;
    uint32_t *sq_tail, *sq_mask, *sq_array, *cq_head, *cq_tail, *cq_mask;
    int nslot, extra, key2, *slot_of, *key_of, *next, *prev, *busy; uint64_t *pin, epoch; long hits, misses, guesses; int loading; uint64_t bytes; // cache; busy: reads outstanding; loading: slots with such reads; guesses: misses that no layer had asked for yet
} VPager;

// `nslot` slots for the keys below key2 and `extra` slots, numbered after them, for the others: two lists that never exchange slots. Without extra slots there is one list.
static inline int v_pager_open(VPager *p, int keys, int nslot, int key2, int extra) {
    memset(p, 0, sizeof *p); struct io_uring_params q; memset(&q, 0, sizeof q); p->nslot = nslot; p->extra = extra; p->key2 = extra ? key2 : keys; const int all = nslot + extra;
    p->fd = (int)syscall(__NR_io_uring_setup, VRING_READS, &q);
    if (p->fd < 0) { snprintf(p->err, sizeof p->err, "io_uring: %s", strerror(errno)); return EIO; }
    size_t s = q.sq_off.array + q.sq_entries * 4, c = q.cq_off.cqes + q.cq_entries * sizeof(struct io_uring_cqe);
    if (!(q.features & IORING_FEAT_SINGLE_MMAP)) { snprintf(p->err, sizeof p->err, "io_uring: kernel too old"); return EIO; }
    p->map_size = s > c ? s : c; p->sqe_size = q.sq_entries * sizeof(struct io_uring_sqe);
    uint8_t *m = mmap(NULL, p->map_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, p->fd, IORING_OFF_SQ_RING); p->map = m == MAP_FAILED ? NULL : m;
    void *e = mmap(NULL, p->sqe_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, p->fd, IORING_OFF_SQES); p->sqe = e == MAP_FAILED ? NULL : e;
    p->slot_of = malloc(keys * sizeof(int)); p->key_of = malloc(all * sizeof(int)); p->next = malloc((all + 2) * sizeof(int)); p->prev = malloc((all + 2) * sizeof(int)); p->busy = calloc(all, sizeof(int)); p->pin = calloc(all, 8);
    if (!p->map || !p->sqe || !p->slot_of || !p->key_of || !p->next || !p->prev || !p->busy || !p->pin) { snprintf(p->err, sizeof p->err, "out of memory"); return EIO; }
    p->sq_tail = (void *)(m + q.sq_off.tail); p->sq_mask = (void *)(m + q.sq_off.ring_mask); p->sq_array = (void *)(m + q.sq_off.array);
    p->cq_head = (void *)(m + q.cq_off.head); p->cq_tail = (void *)(m + q.cq_off.tail); p->cq_mask = (void *)(m + q.cq_off.ring_mask); p->cqe = (void *)(m + q.cq_off.cqes);
    memset(p->slot_of, -1, keys * sizeof(int)); memset(p->key_of, -1, all * sizeof(int));
    for (int l = 0; l < 2; ++l) { const int h = all + l; p->next[h] = p->prev[h] = h; } // nodes all and all + 1 are the list heads
    for (int s = 0; s < all; ++s) { const int h = all + (s >= nslot); p->next[s] = h; p->prev[s] = p->prev[h]; p->next[p->prev[h]] = s; p->prev[h] = s; }
    return 0;
}
static inline void v_pager_close(VPager *p) {
    if (p->sqe) munmap(p->sqe, p->sqe_size);
    if (p->map) munmap(p->map, p->map_size);
    if (p->fd > 0) close(p->fd);
    free(p->slot_of); free(p->key_of); free(p->next); free(p->prev); free(p->busy); free(p->pin); memset(p, 0, sizeof *p);
}
static inline void v_reap(VPager *p) { // take every finished read, without waiting
    uint32_t h = *p->cq_head;
    for (; h != __atomic_load_n(p->cq_tail, __ATOMIC_ACQUIRE); ++h) {
        const struct io_uring_cqe *c = &p->cqe[h & *p->cq_mask]; int len = (int)(uint32_t)c->user_data, slot = (int)(c->user_data >> 32) - 1;
        if (c->res != len && !p->err[0]) snprintf(p->err, sizeof p->err, "read %d of %d bytes: %s", c->res, len, c->res < 0 ? strerror(-c->res) : "short");
        if (c->res > 0) p->bytes += c->res;
        if (slot >= 0 && !--p->busy[slot]) --p->loading;
        --p->inflight;
    }
    __atomic_store_n(p->cq_head, h, __ATOMIC_RELEASE);
}
static inline void v_enter(VPager *p, int wait) { // start the queued reads; `wait`: until at least one finishes
    while (p->queued || wait) {
        int n = (int)syscall(__NR_io_uring_enter, p->fd, p->queued, wait ? 1 : 0, wait ? IORING_ENTER_GETEVENTS : 0, NULL, 0);
        if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) { // nothing of the rest will start
            if (!p->err[0]) snprintf(p->err, sizeof p->err, "io_uring: %s", strerror(errno));
            p->inflight -= p->queued; p->queued = 0; p->dead = 1; break;
        }
        if (n >= 0) { p->queued -= n; if (!p->queued) wait = 0; }
        v_reap(p);
    }
}
static inline void v_read(VPager *p, int fd, uint64_t off, void *dst, uint32_t len, int slot) { // slot -1: not an expert
    if (p->err[0]) return;
    while (p->inflight >= VRING_READS) { v_enter(p, 1); if (p->err[0]) return; }
    uint32_t t = *p->sq_tail, i = t & *p->sq_mask; struct io_uring_sqe *e = &p->sqe[i]; memset(e, 0, sizeof *e);
    e->opcode = IORING_OP_READ; e->fd = fd; e->off = off; e->addr = (uint64_t)(uintptr_t)dst; e->len = len; e->user_data = len | (uint64_t)(slot + 1) << 32;
    p->sq_array[i] = i; __atomic_store_n(p->sq_tail, t + 1, __ATOMIC_RELEASE); ++p->inflight; ++p->queued; if (slot >= 0 && !p->busy[slot]++) ++p->loading;
}
// Wait for every read, also after an error. If the kernel refuses calls, finished reads still show up in the ring, for a limited time.
// Reads left after that keep `inflight` above 0: they may still write, so their memory and the ring must stay.
static inline void v_drain(VPager *p) {
    if (!p->cq_head) return; // never opened, or only in part
    v_enter(p, 0); v_reap(p); while (p->inflight > 0 && !p->dead) v_enter(p, 1);
    for (int t = 0; p->inflight > 0 && !p->stuck; ++t) { if (t == VDRAIN_MS) p->stuck = 1; else usleep(1000); v_reap(p); }
}
static inline void v_filled(VPager *p, const int *s, int n) { // start the queued reads and wait for those into the slots s; others may go on. After an error wait for all
    v_enter(p, 0); v_reap(p); for (int i = 0; i < n; ++i) while (p->busy[s[i]] && !p->err[0]) v_enter(p, 1);
    if (p->err[0]) v_drain(p);
}
static inline void v_front(VPager *p, int s) {
    p->prev[p->next[s]] = p->prev[s]; p->next[p->prev[s]] = p->next[s]; const int h = p->nslot + p->extra + (s >= p->nslot);
    p->next[s] = p->next[h]; p->prev[s] = h; p->prev[p->next[h]] = s; p->next[h] = s;
}
// Slot of `key`, pinned until the next epoch. *miss: the caller must queue the reads that fill it. -1 when every slot is pinned.
static inline int v_lookup(VPager *p, int key, int *miss) {
    int s = p->slot_of[key]; *miss = s < 0;
    if (s >= 0) ++p->hits; else {
        const int h = p->nslot + p->extra + (key >= p->key2);
        for (s = p->prev[h]; s != h && (p->pin[s] == p->epoch || p->busy[s]);) s = p->prev[s];
        if (s == h) return -1;
        if (p->key_of[s] >= 0) p->slot_of[p->key_of[s]] = -1;
        p->key_of[s] = key; p->slot_of[key] = s; ++p->misses;
    }
    v_front(p, s); p->pin[s] = p->epoch; return s;
}
#endif
