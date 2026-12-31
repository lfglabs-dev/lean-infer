/* Parallel chats on one GPU session (SPEC_CARDS/CUDA_RESIDENT.md). Every request runs its own loop in its own thread:
   take the session, run the prompt, then either keep the session (alone) or move to a slot and ask for one step at a time.
   A shared step starts when every chat in a slot has asked, on the thread that asked last. All functions from s_chats on are called with the lock held.
   The lock is held during GPU work and is first come, first served: a plain mutex lets the thread that just ran a step take it again before a new request. */
#ifndef LINFER_CUDA_SHARE_H
#define LINFER_CUDA_SHARE_H
#include "resident.h"
#include <pthread.h>

typedef struct {
    pthread_mutex_t mu; pthread_cond_t cv; uint64_t tail, head, news; // the lock: tickets given out and served; calls of s_tell. Guarded by mu
    LinferResident *r;                                                // this and all that follows, also inside r, is guarded by the lock
    int held, waiting; uint64_t steps;                        // the session has an owner; threads waiting for it; shared steps so far
    struct { int asked, rc; RAsk q; } c[RCHATS];
} RShare;

static inline void s_ticket(RShare *s) { const uint64_t t = s->tail++; while (s->head != t) pthread_cond_wait(&s->cv, &s->mu); }
static inline void s_lock(RShare *s) { pthread_mutex_lock(&s->mu); s_ticket(s); pthread_mutex_unlock(&s->mu); }
static inline void s_unlock(RShare *s) { pthread_mutex_lock(&s->mu); ++s->head; pthread_cond_broadcast(&s->cv); pthread_mutex_unlock(&s->mu); }
static inline void s_tell(RShare *s) { pthread_mutex_lock(&s->mu); ++s->news; pthread_cond_broadcast(&s->cv); pthread_mutex_unlock(&s->mu); } // something changed that others wait for
static inline void s_wait(RShare *s) { // give up the lock until the next s_tell
    pthread_mutex_lock(&s->mu); const uint64_t n = s->news; ++s->head; pthread_cond_broadcast(&s->cv);
    while (s->news == n) pthread_cond_wait(&s->cv, &s->mu);
    s_ticket(s); pthread_mutex_unlock(&s->mu);
}
static inline int s_chats(const RShare *s) { int n = 0; for (int i = 0; i < s->r->chats; ++i) n += s->r->chat[i].used; return n; }
static inline void s_take(RShare *s) { ++s->waiting; while (s->held) s_wait(s); --s->waiting; s->held = 1; }
static inline void s_release(RShare *s) { s->held = 0; s_tell(s); }
// The owner should move to a slot: somebody waits for the session or decodes in a slot. Never without slots.
static inline int s_crowded(const RShare *s) { return s->r->chats && (s->waiting || s_chats(s)); }
static inline int s_move(RShare *s, int32_t *slot) { // the owner's chat goes to a free slot and the session becomes free
    int k = 0; while (k < s->r->chats && s->r->chat[k].used) ++k;
    s->r->bad = k == s->r->chats ? "no free slot" : NULL; if (!s->held || s->r->bad) return EINVAL;
    const int rc = linfer_resident_move(s->r, k); if (rc) return rc;
    s->c[k].asked = 0; *slot = k; s_release(s); return 0;
}
static inline int s_drop(RShare *s, int slot) { const int rc = linfer_resident_drop(s->r, slot); if (!rc) s_tell(s); return rc; } // the others may now be complete
static inline void s_run(RShare *s) { // one shared step for all chats, if all have asked
    RAsk q[RCHATS]; int n = 0;
    for (int i = 0; i < s->r->chats; ++i) if (s->r->chat[i].used) { if (!s->c[i].asked) return; q[n++] = s->c[i].q; }
    if (!n) return;
    const int rc = linfer_resident_shared(s->r, n, q);
    for (int i = 0; i < n; ++i) { const int k = q[i].slot; s->c[k].asked = 0; s->c[k].rc = rc; s->c[k].q = q[i]; }
    ++s->steps; s_tell(s);
}
static inline int s_step_top(RShare *s, int slot, int32_t tok, int width, RTop *top, RAsk *out) { // top: RAsk. tok, up to width - 1 drafts and the greedy token after each; linfer_resident_keep must follow. A bad request fails alone
    LinferResident *r = s->r; r->bad = NULL; if (r->err[0]) return EIO;
    if (slot < 0 || slot >= r->chats || !r->chat[slot].used || s->c[slot].asked || width < 1 || width > RSTEP) return EINVAL;
    r->bad = r->chat[slot].open ? "a step is still open" : tok < 0 || tok >= RVOCAB ? "token out of range" : r->chat[slot].pos > r_maxpos(r) - width ? r_ctx_msg(r, r_maxpos(r)) : NULL; if (r->bad) return EINVAL;
    s->c[slot].q = (RAsk){ .slot = slot, .width = width, .tok = { tok }, .top = top }; s->c[slot].asked = 1; s_run(s);
    while (s->c[slot].asked) {
        s_wait(s); if (!s->c[slot].asked) break;
        if (r->err[0]) { s->c[slot].asked = 0; return EIO; } // another thread's driver error; it tells when it gives back its slot or the session
        s_run(s);
    }
    *out = s->c[slot].q; return s->c[slot].rc;
}
static inline int s_step(RShare *s, int slot, int32_t tok, int width, RAsk *out) { return s_step_top(s, slot, tok, width, NULL, out); }
// Called between the chunks of a prompt: chats in slots get one step per chunk.
static inline void s_between(void *p) { RShare *s = p; const uint64_t k = s->steps; while (s_chats(s) && s->steps == k && !s->r->err[0]) s_wait(s); }
#endif
