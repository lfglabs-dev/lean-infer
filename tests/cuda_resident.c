/* The host state machine of cuda/resident.h against a scripted driver: no GPU, no model.
   Covers container bounds, step positions, rejected drafts, staging reuse, sticky errors and parallel chats (cuda/share.h). */
#include "../cuda/share.h"
#include <math.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__, #x, r ? r->err : ""); exit(1); } } while (0)
static LinferResident *r;
static RStep steps[4096];
static int32_t sent[4096][RCHUNK], sent_n[4096], reply[RSTEP];
static int nstep, nsent, syncs, launches, captures, fail_launch, fail_copy, echo, passes; /* echo: the token after t is t + 1 */
static RRow row[RCHATS]; static int nrow;

static int ok_ctx(void *c) { (void)c; return 0; }
static int ok_pop(void **c) { *c = NULL; return 0; }
static int m_alloc(Dev *p, size_t n) { void *q = NULL; if (posix_memalign(&q, 64, n)) return 2; *p = (Dev)(uintptr_t)q; return 0; }
static int m_set(Dev p, unsigned char v, size_t n) { (void)v; (void)n; return p ? 0 : 1; }
static int m_in(Dev d, const void *s, size_t n) { memcpy((void *)(uintptr_t)d, s, n); return 0; }
static int m_in_async(Dev d, const void *s, size_t n, void *q) {
    (void)q;
    if (d == r->st) memcpy(&steps[nstep++ & 4095], s, n);
    if (d == r->tok) { memcpy(sent[nsent & 4095], s, n); sent_n[nsent++ & 4095] = (int)(n / 4); }
    if (d == r->crow) { memcpy(row, s, n); nrow = (int)(n / sizeof *row); }
    return 0;
}
static int m_out_async(void *d, Dev s, size_t n, void *q) { (void)s; (void)q; if (!echo) { memcpy(d, reply, n); return 0; }
    const int k = (nsent - 1) & 4095, m = (int)(n / 4);
    if (m == 2 * sent_n[k]) { for (int i = 0; i < m / 2; ++i) { const int32_t t = sent[k][i]; const float p = t == 777 ? NAN : t % 7 ? .95f : .1f; ((int32_t *)d)[i] = t + (t % 5 ? 1 : 2); memcpy((int32_t *)d + m / 2 + i, &p, 4); } ++passes; return 0; } /* drafts: every fifth is wrong */ for (int i = 0; i < m; ++i) ((int32_t *)d)[i] = sent[k][sent_n[k] - m + i] + 1;
    return 0; }
static Dev moved[4096][2]; static int nmoved;
static int real; /* copies between device buffers are carried out */
static int m_copy(Dev a, Dev b, size_t n, void *q) { (void)q; if (real && !fail_copy) memcpy((void *)(uintptr_t)a, (void *)(uintptr_t)b, n); moved[nmoved & 4095][0] = a; moved[nmoved++ & 4095][1] = b; return fail_copy; }
static int tensor; /* launches of kernels that add in another order than those of a step of at most RSTEP rows */
static int m_launch(void *f, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned g, unsigned h, void *s, void **p, void **x) {
    (void)a; (void)e; (void)g; (void)h; (void)s; (void)x;
    CHECK(b && c && d && p); ++launches; for (int i = 0; f && i < RK_COUNT; ++i) if (f == r->k[i]) tensor += i == RK_gemmtc8 || i == RK_gemmtc16 || i == RK_gemmtc32 || i == RK_exwtc7; return fail_launch;
}
static int m_sync(void *s) { (void)s; ++syncs; return 0; }
static int m_begin(void *s, int mode) { (void)s; CHECK(mode == 2); ++captures; return 0; }
static int m_end(void *s, void **g) { (void)s; *g = &captures; return 0; }
static int m_inst(void **x, void *g, unsigned f) { (void)g; (void)f; *x = &captures; return 0; }
static int m_run(void *x, void *s) { (void)x; (void)s; return fail_launch; }

static void fresh(void) {
    if (r) { free(r->slot); free(r->t); free(r); }
    r = calloc(1, sizeof *r); CHECK(r);
    r->cuCtxPushCurrent_v2 = ok_ctx; r->cuCtxPopCurrent_v2 = ok_pop; r->cuMemAlloc_v2 = m_alloc; r->cuMemsetD8_v2 = m_set; r->cuMemcpyHtoD_v2 = m_in;
    r->cuMemcpyHtoDAsync_v2 = m_in_async; r->cuMemcpyDtoHAsync_v2 = m_out_async; r->cuMemcpyDtoDAsync_v2 = m_copy; r->cuLaunchKernel = m_launch; r->cuStreamSynchronize = m_sync;
    r->cuStreamBeginCapture_v2 = m_begin; r->cuStreamEndCapture = m_end; r->cuGraphInstantiateWithFlags = m_inst; r->cuGraphDestroy = ok_ctx; r->cuGraphLaunch = m_run;
    r->slot = calloc(1, 64 << 20); CHECK(r->slot); r->out = (int32_t *)(r->slot + RSLOTS);
    r->st = 8; r->tok = 16; r->rows = 24; r->plecv = 32; r->amax = 40;
    for (int l = 0; l < RLAYERS; ++l) { r->l[l].sa = l % 4 == 3; r->l[l].rec = r->l[l].cv = 64; }
    for (int h = 0; h < 16; ++h) { r->vs[h] = 97 + h; r->vo[h] = 1000 * h; }
    r->mult[0] = 3; r->mult[1] = 5; r->mult[2] = 7;
    nstep = nsent = syncs = launches = captures = fail_launch = fail_copy = echo = passes = 0;
}

static void put(uint8_t *p, uint64_t v, int n) { memcpy(p, &v, n); }
static int table(int edit) { /* one bank, one 64x64 4-bit tensor (2176 bytes) at file offset 4096 */
    static uint8_t f[4096 + 2176]; memset(f, 0, sizeof f);
    uint8_t *b = f + 64, *t = f + 96; put(f + 16, 1, 4); put(f + 20, 1, 4); put(b, 7, 4); put(b + 16, 4096, 8);
    memcpy(t, "x", 2); put(t + 68, 2, 2); put(t + 72, 64, 4); put(t + 76, 64, 4); put(t + 80, 64, 4); put(t + 84, 7, 4); put(t + 88, 0, 8); put(t + 96, 2176, 8);
    switch (edit) {
        case 1: put(f + 16, 5000, 4); break;       /* too many banks */
        case 2: put(f + 20, 4097, 4); break;       /* too many tensors */
        case 3: put(t + 84, 8, 4); break;          /* unknown bank */
        case 4: put(t + 88, 16, 8); break;         /* runs past the file */
        case 5: put(t + 88, UINT64_MAX - 7, 8); break; /* offset wraps */
        case 6: put(t + 76, 128, 4); break;        /* payload shorter than its tiles */
        case 7: put(b + 16, UINT64_MAX - 3, 8); break; /* bank wraps */
        case 8: put(t + 76, 0, 4); break;          /* no rows */
        case 10: put(t + 76, INT32_MAX, 4); break; /* tile count near overflow */
        case 9: put(b + 16, 4088, 8); break;       /* unaligned tiles */
        case 11: put(t + 68, 6, 2); put(b + 16, 4092, 8); break; /* unaligned float32 */
        case 12: put(t + 72, 0, 4); break;         /* loads, but no matrix: rotation missing */
        case 13: put(t + 68, 0, 2); break;         /* 2-bit tile, as experts may be stored */
        case 14: put(t + 68, 7, 2); break;         /* loads, but no matrix: unknown format */
        case 15: put(t + 68, 1, 2); break;         /* 3-bit tile, as dense projections may be stored */
        default: break;
    }
    char path[] = "build-resident-XXXXXX"; int fd = mkstemp(path); CHECK(fd >= 0 && write(fd, f, sizeof f) == (ssize_t)sizeof f); close(fd);
    fresh(); r_table(r, path); unlink(path); int bad = r->err[0] != 0;
    if (!bad) {
        const int bits = r_bits(r, "x", "", 2, 4); CHECK(r->nt == 1 && r_find(r, "x", "") && !r_find(r, "y", "") && bits == (edit == 13 ? 2 : 4) && r_bits(r, "y", "", 2, 4) == 4);
        RMat m = r_mat(r, "x", "", bits, 64, 64); bad = r->err[0] != 0;
        if (!bad) { CHECK(m.w == r->G + 4096 && m.bits == bits && m.off == (bits == 2 ? -1.5f : -8.f)); r_mat(r, "x", "", 8, 64, 64); CHECK(r->err[0]); }
    }
    if (edit == 0 || edit == 13 || edit == 15) { /* dense projections: 3 or 4 bits, nothing else */
        r->err[0] = 0; RMat m = r_dense(r, "x", "", 64, 64); CHECK(edit == 13 ? r->err[0] && !m.w : !r->err[0] && m.w == r->G + 4096 && m.bits == (edit ? 3 : 4) && m.off == (edit ? -4.f : -8.f));
    }
    if (edit == 0 || edit == 12) { /* a 4-bit matrix that must not be rotated */
        r->err[0] = 0; RMat m = r_mat_in(r, "x", "", 4, 0, 64, 64); CHECK(edit ? !r->err[0] && m.w && m.bits == 4 && m.off == -8.f : r->err[0] && !m.w);
    }
    free((void *)(uintptr_t)r->G); return bad;
}

/* Twelve threads send requests of different lengths; every chat must see its own tokens and positions. */
enum { THREADS = 12, REQUESTS = 4 };
static RShare share = { .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER };
static int together, longest; /* most rows in a shared step, longest chain that was kept */
/* One shared step of a chat; every token must follow the one before it, and the rows must hold the chain. Returns the number of tokens kept. */
static int step(RShare *s, int slot, int32_t *t, int width) {
    RAsk q; const int pos = r->chat[slot].pos; CHECK(!s_step(s, slot, *t, width, &q) && q.slot == slot && q.n >= 1 && q.n <= width && q.tok[0] == *t);
    int k = 1; for (int i = 0; i < q.n; ++i) CHECK(q.next[i] == q.tok[i] + 1); while (k < q.n && q.tok[k] == q.next[k - 1]) ++k;
    CHECK(linfer_resident_keep(r, slot, 0) == EINVAL && linfer_resident_keep(r, slot, q.n + 1) == EINVAL && !linfer_resident_keep(r, slot, k) && linfer_resident_keep(r, slot, 1) == EINVAL);
    CHECK(r->chat[slot].pos == pos + k && r->chat[slot].last[0] == q.tok[k - 1]); *t = q.next[k - 1]; if (k > longest) longest = k; return k;
}
static void *client(void *arg) {
    const int id = (int)(intptr_t)arg; RShare *s = &share;
    for (int q = 0; q < REQUESTS; ++q) {
        const int n = 5 + 53 * ((id * 7 + q) % 6), gen = 20 + 9 * ((id + q) % 5); int32_t p[300], t, slot = -1; for (int i = 0; i < n; ++i) p[i] = 1000 * (id + 1) + 100 * q + i;
        s_lock(s); s_take(s); s_unlock(s);
        s_lock(s); int crowd = s_crowded(s); CHECK(!linfer_resident_prefill(r, p, n, id & 1, &t) && t == p[n - 1] + 1); s_unlock(s);
        for (int i = 0, bad = 0; i < gen;) {
            s_lock(s); if (slot < 0 && (crowd || s_crowded(s))) CHECK(!s_move(s, &slot)); s_unlock(s);
            s_lock(s); int32_t x;
            if (slot < 0) { CHECK(!linfer_resident_verify(r, &t, 1, &x, NULL) && !linfer_resident_accept(r, 1) && r->len == n + ++i && x == t + 1); t = x; }
            else { RAsk q; if (i > 6 && !bad++) CHECK(s_step(s, slot, -1, 1, &q) == EINVAL && strstr(r->bad, "range")); /* a bad request fails alone */
                i += step(s, slot, &t, 1 + id % RSTEP); CHECK(r->chat[slot].pos == n + i && t == p[n - 1] + 1 + i); if (nrow > together) together = nrow; }
            s_unlock(s);
        }
        s_lock(s); if (slot < 0) s_release(s); else CHECK(!s_drop(s, slot)); s_unlock(s);
    }
    return NULL;
}
static void *stuck(void *arg) { RAsk x; (void)arg; s_lock(&share); CHECK(s_step(&share, 0, 5, 1, &x) == EIO && !share.c[0].asked && !s_drop(&share, 0)); s_unlock(&share); return NULL; }
static void parallel(void) {
    int32_t p[20], t, slot; RAsk q; for (int i = 0; i < 20; ++i) p[i] = 10 + i;
    fresh(); echo = 1; r->crow = 48; share.r = r; r->between = s_between; r->between_arg = &share;
    s_lock(&share); s_take(&share); CHECK(!s_crowded(&share) && s_move(&share, &slot) == EINVAL && linfer_resident_chats(r, 0) == EINVAL && linfer_resident_chats(r, RCHATS + 1) == EINVAL);
    r->chats = THREADS; CHECK(!s_crowded(&share) && s_move(&share, &slot) == EINVAL && strstr(r->bad, "empty")); /* slots without memory: the scripted driver never touches it */
    /* a chat of 20 tokens moves with its pending updates; the shared step uses its position and then flushes like the session */
    CHECK(!linfer_resident_prefill(r, p, 20, 0, &t)); for (int i = 0; i < 18; ++i) CHECK(!linfer_resident_verify(r, &t, 1, &t, NULL) && !linfer_resident_accept(r, 1));
    CHECK(r->npend == 2 && !s_move(&share, &slot) && !share.held && s_crowded(&share) && s_step(&share, slot + 1, t, 1, &q) == EINVAL && s_step(&share, slot, t, 0, &q) == EINVAL && s_step(&share, slot, t, 9, &q) == EINVAL);
    const int32_t h = r->hist[37]; const int nsl = r->nslot == RSLOTS ? 0 : r->nslot;
    const int32_t t0 = t; CHECK(step(&share, slot, &t, 1) == 1 && nrow == 1 && row[0].slot == slot && row[0].n == 1 && row[0].s.pos == 38 && row[0].s.np == 2 && !row[0].s.flush);
    const uint64_t x2 = (uint64_t)t0 * 3 ^ (uint64_t)h * 5; CHECK(r->slot[nsl].rows[3] == (int64_t)(x2 % 100 + 3000)); /* Engram row from the chat's own history */
    for (int i = 0; i < 20; ++i) CHECK(step(&share, slot, &t, 1) == 1 && row[0].s.flush == (i == 13) && row[0].s.pos == 39 + i);
    /* the limit of a chat in a slot is that of the session, whose size its memory has */
    const int32_t at = r->chat[slot].pos; r->maxpos = 4096; r->chat[slot].pos = RMAXPOS; CHECK(step(&share, slot, &t, 1) == 1 && row[0].s.pos == RMAXPOS);
    r->chat[slot].pos = 4093; CHECK(s_step(&share, slot, t, 4, &q) == EINVAL && strstr(r->bad, "4096")); r->maxpos = 0; r->chat[slot].pos = at;
    r->chat[slot].pos = RMAXPOS - 3; CHECK(s_step(&share, slot, t, 4, &q) == EINVAL && strstr(r->bad, "2048") && !s_step(&share, slot, t, 3, &q) && s_step(&share, slot, t, 1, &q) == EINVAL && strstr(r->bad, "open")); CHECK(!s_drop(&share, slot) && s_drop(&share, slot) == EINVAL && !s_crowded(&share)); s_unlock(&share);
    /* drafts: the drafter gets the accepted tokens it has not seen, then the anchor */
    int32_t two[2], a[2]; s_lock(&share); for (int i = 0; i < 2; ++i) { s_take(&share); for (int k = 0; k < 20; ++k) p[k] = 101 + 100 * i + k; CHECK(!linfer_resident_prefill(r, p, 20, 1, a + i) && !s_move(&share, two + i) && r->chat[two[i]].hid == 1); }
    for (int i = 0; i < 2; ++i) { s_drop(&share, two[1 - i]); int all = 0; while (all < 40) { const int left = r->chat[two[i]].hid, k0 = nsent; const int k = step(&share, two[i], a + i, 8); all += k; CHECK(r->chat[two[i]].hid == k && row[0].n == nrow && row[nrow - 1].i == nrow - 1 && row[nrow - 1].s.pos == row[0].s.pos + nrow - 1);
            CHECK(sent_n[k0 & 4095] == (left > 1 ? left - 1 : 1)); if (left > 1) CHECK(sent[(k0 + 1) & 4095][0] == sent[k0 & 4095][left - 2] + 1); }
        CHECK(all >= 40); r->chat[two[1 - i]].used = 1; }
    /* both in one step: chat 0 stops at its first draft, the other row moves up in the drafter's states and goes on; NaN also stops a chain */
    for (int nan = 0; nan < 2; ++nan) { r->pmhy = 1 << 30; r->chid = 1ull << 40; nmoved = 0; const int first = nsent;
        RAsk w[2] = { { .slot = two[0], .width = 8, .tok = { nan ? 777 : 7 * 31 } }, { .slot = two[1], .width = 5, .tok = { 7 * 31 + 1 } } }; const int p0 = r->chat[two[0]].pos, p1 = r->chat[two[1]].pos, fill = r->chat[two[0]].hid + r->chat[two[1]].hid - 2;
        CHECK(!linfer_resident_shared(r, 2, w) && w[0].n == 1 && w[0].drafted == 1 && w[1].n == 5 && w[1].drafted == 4 && nsent - first == 5 + (fill > 0));
        int up = 0; for (int i = 0; i < nmoved; ++i) up += moved[i][0] == r->pmhy && moved[i][1] == r->pmhy + RHW * 4; CHECK(up == 1);
        CHECK(nrow == 6 && row[0].slot == two[0] && row[0].n == 1 && row[0].s.pos == p0 && row[1].slot == two[1] && row[1].n == 5 && row[5].i == 4 && row[5].n == 0 && row[5].s.pos == p1 + 4 && w[1].next[4] == w[1].tok[4] + 1);
        CHECK(!linfer_resident_keep(r, two[0], 1) && !linfer_resident_keep(r, two[1], 2) && r->chat[two[1]].hid == 2 && r->chat[two[1]].t[0] == w[1].tok[1]); }
    CHECK(longest > 3); s_drop(&share, two[0]); s_drop(&share, two[1]); for (int i = 0; i < 20; ++i) p[i] = 10 + i;
    s_unlock(&share);
    pthread_t th[THREADS]; for (intptr_t i = 0; i < THREADS; ++i) CHECK(!pthread_create(th + i, NULL, client, (void *)i));
    for (int i = 0; i < THREADS; ++i) CHECK(!pthread_join(th[i], NULL));
    CHECK(together > RSTEP && !share.held && !share.waiting && !s_chats(&share));
    /* a driver error reaches every chat and nobody waits forever */
    s_lock(&share); for (int i = 0; i < 2; ++i) { s_take(&share); CHECK(!linfer_resident_prefill(r, p, 20, 0, &t) && !s_move(&share, &slot)); }
    share.c[0].asked = 1; share.c[0].q = (RAsk){ .slot = 0, .width = 1, .tok = { 5 } }; fail_launch = 700; CHECK(s_step(&share, 1, 5, 1, &q) == EIO && share.c[0].rc == EIO && !share.c[0].asked); s_unlock(&share);
    /* a driver error while a chat moves: its slot stays free, the session can be given back, and a chat that waits for a step gets the error */
    fresh(); echo = 1; r->crow = 48; r->chats = THREADS; share.r = r; share.held = 0; s_lock(&share);
    for (int i = 0; i < 2; ++i) { s_take(&share); CHECK(!linfer_resident_prefill(r, p, 20, 0, &t)); if (!i) CHECK(!s_move(&share, &slot) && !slot); }
    r->chat[1].used = 1; pthread_t w; CHECK(!pthread_create(&w, NULL, stuck, NULL)); while (!share.c[0].asked) { s_unlock(&share); sched_yield(); s_lock(&share); } r->chat[1].used = 0; /* chat 0 waits for a second one */
    fail_copy = 700; slot = -1; CHECK(s_move(&share, &slot) == EIO && slot == -1 && share.held && s_chats(&share) == 1); s_release(&share); s_unlock(&share);
    CHECK(!pthread_join(w, NULL)); s_lock(&share); CHECK(!s_chats(&share) && !share.held); s_unlock(&share);
}

/* A shared step of more than RSTEP rows uses the kernels of a single chat's step; a chunk of a prompt need not. */
static void order(void) {
    fresh(); for (int i = 0; i < RK_COUNT; ++i) r->k[i] = r->k + i;
    for (int l = 0; l < RLAYERS; ++l) { RLayer *y = r->l + l; RMat *m[] = { &y->qkv, &y->z, &y->da, &y->db, &y->out, &y->q, &y->k, &y->v, &y->o, &y->gate, &y->shg, &y->shu, &y->shd, &y->shw, &y->gu, &y->ex }; for (size_t i = 0; i < sizeof m / sizeof *m; ++i) *m[i] = (RMat){ .rows = 64, .bits = 7 }; }
    tensor = 0; r->par = 1; for (int M = 1; M <= RCHATS; ++M) r_backbone(r, M, M, 0); CHECK(!tensor && !r->err[0]);
    r->par = 0; r_backbone(r, RSTEP, RSTEP, 0); CHECK(!tensor); r_backbone(r, RSTEP + 1, 1, 0); CHECK(tensor > 2 * RLAYERS && !r->err[0]);
}

/* Sampled rows get the best tokens of their own row, RSTEP rows at a time; groups without a sampled row are not computed. */
static int groups, group[8], rooms, seen, seen_rows; /* seen: the group whose activations the last matrix product read */
static int t_launch(void *f, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned g, unsigned h, void *s, void **p, void **x) {
    (void)f; (void)a; (void)b; (void)c; (void)d; (void)e; (void)g; (void)h; (void)s; (void)x; const RJobs *J = p[0]; const Dev o = J->j[0].q - r->qp, size = RSTEP * 32 * RQA;
    CHECK(J->n == 1 && J->j[0].y == r->lg && J->j[0].ystride == RVOCAB && J->j[0].m.w == r->head.w && o % size == 0); seen = (int)(o / size); seen_rows = J->M; return 0;
}
static int t_out(void *d, Dev s, size_t n, void *q) {
    (void)q; CHECK(s == r->lg && d == r->scores && n % (4 * RVOCAB) == 0 && n <= 4ull * RSTEP * RVOCAB && seen == group[groups] && seen_rows == (int)(n / 4 / RVOCAB)); memset(d, 0, n);
    for (size_t m = 0; m < n / 4 / RVOCAB; ++m) for (int k = 0; k < 2; ++k) r->scores[m * RVOCAB + 1000 * k + seen * RSTEP + m] = 9.f - k; /* tokens name the row */
    ++groups; return 0;
}
static int t_room(void **p, size_t n, unsigned f) { (void)f; ++rooms; return !(*p = malloc(n)); }
static void sampled(void) {
    fresh(); r->cuMemcpyDtoHAsync_v2 = t_out; r->cuMemHostAlloc = t_room; r->cuLaunchKernel = t_launch; r->lg = 4096; r->qp = 1 << 20; r->head = (RMat){ .rows = RVOCAB, .bits = 4, .w = 77 };
    RTop *best = malloc(RCHATS * RTOP * sizeof *best); CHECK(best);
    for (int c = 0; c < 200; ++c) {
        RTop *to[RCHATS]; const int n = 1 + c * 7 % RCHATS; int want = 0, k = 0; memset(best, 0xee, RCHATS * RTOP * sizeof *best);
        for (int m = 0; m < n; ++m) to[m] = (c * 31 + m * m * 17) % (2 + c % 9) == 0 ? best + (size_t)k++ * RTOP : NULL;
        for (int g = 0; g * RSTEP < n; ++g) for (int m = g * RSTEP; m < n && m < (g + 1) * RSTEP; ++m) if (to[m]) { group[want++] = g; break; }
        groups = 0; r_tops(r, n, to); CHECK(!r->err[0] && groups == want);
        for (int m = 0; m < n; ++m) CHECK(!to[m] || (to[m][0].tok == (uint32_t)m && to[m][0].score == 9.f && to[m][1].tok == 1000u + m && to[m][2].score == 0.f && to[m][2].tok != to[m][3].tok));
        CHECK(k == RCHATS || best[(size_t)k * RTOP].tok == 0xeeeeeeeeu);
    }
    CHECK(rooms == 1); free(r->scores); r->scores = NULL; snprintf(r->err, sizeof r->err, "x"); r_tops(r, 1, &best); CHECK(rooms == 1 && !r->scores); free(best);
}

/* Kept starts of prompts. Kernels do nothing here, so each buffer holds one byte value per prompt: after a prompt the loaded part shows the old value. */
enum { KMAX = 4096 };
static uint8_t *state[3 * RLAYERS + 3]; static size_t size[3 * RLAYERS + 3]; static int states, allocs, frees, no_memory;
static Dev buffer(size_t n) { state[states] = malloc(n); CHECK(state[states]); size[states] = n; return (Dev)(uintptr_t)state[states++]; }
static int k_alloc(Dev *p, size_t n) { if (no_memory) return 2; ++allocs; return m_alloc(p, n); }
static int k_free(Dev p) { ++frees; free((void *)(uintptr_t)p); return 0; }
static void paint(int v) { for (int i = 0; i < states; ++i) memset(state[i], v, size[i]); }
static int all(Dev d, uint64_t from, uint64_t n, int v) { const uint8_t *p = (const uint8_t *)(uintptr_t)d + from; for (uint64_t i = 0; i < n; ++i) if (p[i] != v) return 0; return 1; }
static int holds(int n, int mtp, int old, int new) { /* the state after n tokens is the old one, everything behind it is untouched */
    const uint64_t N = (uint64_t)n, at = N & 2047, w = r->kv_i8 ? 512 : 2048;
    for (int l = 0; l <= RLAYERS; ++l) { const RLayer *y = l < RLAYERS ? r->l + l : &r->mt; const int v = l < RLAYERS || mtp ? old : new;
        if (l < RLAYERS && !y->sa) { if (!all(y->rec, 0, 32 * 128 * 128 * 4, old) || !all(y->cv, at * RHW * 4, 3 * RHW * 4, old) || !all(y->cv, (at + 3) * RHW * 4, RHW * 4, new)) return 0; continue; }
        for (int i = 0; i < 2; ++i) { const Dev d = i ? y->V : y->K;
            if (!all(d, 0, N * w, v) || !all(d, N * w, (KMAX - N) * w, new)) return 0;
            if (r->kv_i8 && (!all(d, KMAX * 512, N * 8, v) || !all(d, KMAX * 512 + N * 8, (KMAX - N) * 8, new))) return 0; } }
    return all(r->plecv, at * RHW * 4, 9 * RHW * 4, old) && all(r->plecv, (at + 9) * RHW * 4, RHW * 4, new);
}
static void fresh_kept(void) { for (int i = 0; i < RKEPT; ++i) r_kept_free(r, r->kept + i); CHECK(!r->err[0]); }
static int kept(void) { int n = 0; for (int i = 0; i < RKEPT; ++i) n += r->kept[i].d != 0; return n; }
static int start(const int32_t *t, int n, int mtp, int v) { /* run a prompt over a state painted v; returns where it started */
    int32_t next; paint(v); const int at = nstep; CHECK(!linfer_resident_prefill(r, t, n, mtp, &next) && r->len == n && !r->err[0] && (!mtp || r->mtpos == n - 1) && !memcmp(r->dhist, t, 4 * (size_t)n));
    CHECK(steps[at].pos == r->reused && r->cv_epoch == (n - 1) / RCHUNK * RCHUNK >> 11); return r->reused;
}
__attribute__((unused)) static void reuse(int i8) {
    static int32_t a[KMAX], b[KMAX]; for (int i = 0; i < KMAX; ++i) a[i] = b[i] = 1 + i;
    fresh(); while (states) free(state[--states]);
    r->maxpos = KMAX; r->kv_i8 = i8; r->dhist = calloc(KMAX, 4); r->cuMemAlloc_v2 = k_alloc; r->cuMemFree_v2 = k_free; r->kept_cap = 1ull << 40; allocs = frees = no_memory = 0; real = 1;
    for (int l = 0; l < RLAYERS; ++l) if (!r->l[l].sa) { r->l[l].rec = buffer(32 * 128 * 128 * 4); r->l[l].cv = l < 4 ? buffer((3 + 2048 + RCHUNK) * RHW * 4) : r->l[l & 3].cv; } /* 70 MB each, so the layers share them */
    for (int l = 0; l <= RLAYERS; ++l) { RLayer *y = l < RLAYERS ? r->l + l : &r->mt; if (l == RLAYERS || y->sa) { y->K = buffer(KMAX * (i8 ? 520 : 2048)); y->V = buffer(KMAX * (i8 ? 520 : 2048)); } }
    r->plecv = buffer((9 + 2048 + RCHUNK) * RHW * 4);
    /* the last whole chunk before the end is kept: 640 of 700, and 512 of 655, as 640 is too close to the end */
    CHECK(!start(a, 700, 1, 1) && kept() == 1 && r->kept[RKEPT - 1].n == 640); b[690] = 9;
    CHECK(start(b, 900, 1, 2) == 640 && holds(640, 1, 1, 2) && kept() == 2);
    CHECK(start(b, 655, 1, 3) == 640 && start(b, 641, 1, 4) == 640 && holds(640, 1, 1, 4) && kept() == 2);
    fresh_kept(); CHECK(!start(a, 655, 1, 1) && kept() == 1 && start(a, 655, 1, 2) == 512 && holds(512, 1, 1, 2));
    /* two prompts part at token 300: the third one starts there, and the kept state is that of the second one */
    fresh_kept(); b[690] = a[690]; b[300] = 9; CHECK(!start(a, 700, 1, 1) && !start(b, 700, 1, 2) && kept() == 3); b[300] = 8; CHECK(start(b, 1000, 1, 3) == 256 && holds(256, 1, 2, 3));
    /* the drafter's last entry holds the next token: a prompt that differs in token 640 does not start there but one chunk earlier, next time */
    fresh_kept(); b[300] = a[300]; b[640] = 9; CHECK(!start(a, 700, 1, 1) && !start(b, 700, 1, 2)); b[640] = 8; CHECK(start(b, 700, 1, 3) == 512 && holds(512, 1, 2, 3)); b[640] = a[640]; b[641] = 9; CHECK(start(b, 700, 1, 4) == 640 && holds(640, 1, 1, 4)); b[641] = a[641];
    /* past position 2,048 the convolution rows start over */
    fresh_kept(); CHECK(!start(a, 2600, 1, 1) && start(a, 2601, 1, 2) == 2560 && holds(2560, 1, 1, 2)); fresh_kept(); CHECK(!start(a, 2100, 1, 1) && start(a, 2101, 1, 2) == 2048 && holds(2048, 1, 1, 2));
    /* a state without the drafter's cache does not serve a prompt that drafts, the other way round it does */
    fresh_kept(); CHECK(!start(a, 700, 0, 1) && !start(a, 700, 1, 2) && start(a, 700, 0, 3) == 640);
    fresh_kept(); CHECK(!start(a, 700, 0, 1) && start(a, 700, 0, 2) == 640 && holds(640, 0, 1, 2));
    /* never the whole prompt, nothing short, nothing with a wrong token */
    fresh_kept(); CHECK(!start(a, 656, 1, 1) && kept() == 1 && !start(a, 640, 1, 2)); fresh_kept(); CHECK(!start(a, 271, 1, 1) && !kept() && !start(a, 272, 1, 1) && kept() == 1); b[300] = a[300]; b[0] = 9; CHECK(!start(b, 700, 1, 2)); b[0] = a[0];
    /* the budget holds two: the least recently used one goes. A budget below one state, no memory and no budget keep nothing and fail nothing */
    fresh_kept(); CHECK(!start(a, 700, 1, 1)); r->kept_cap = 2 * r->kept[RKEPT - 1].bytes; b[0] = 9; CHECK(!start(b, 700, 1, 2) && start(a, 700, 1, 3) == 640); b[0] = 8; CHECK(!start(b, 700, 1, 4) && kept() == 2 && start(a, 700, 1, 5) == 640); b[0] = 9; CHECK(!start(b, 700, 1, 6)); b[0] = a[0];
    fresh_kept(); r->kept_cap = 1000; CHECK(!start(a, 700, 1, 1) && !kept()); r->kept_cap = 1ull << 40; no_memory = 1; CHECK(!start(a, 700, 1, 1) && !kept()); no_memory = 0; r->kept_cap = 0; CHECK(!start(a, 700, 1, 1) && !kept());
    /* more prompts than places */
    r->kept_cap = 1ull << 40; CHECK(!start(a, 700, 1, 1)); r->fresh = 1; CHECK(!start(a, 900, 1, 2) && kept() == 1); r->fresh = 0; CHECK(start(a, 900, 1, 3) == 640 && holds(640, 1, 1, 3)); fresh_kept(); /* a whole run on request */
    for (int i = 0; i < RKEPT + 3; ++i) { b[0] = 100 + i; CHECK(!start(b, 272, 1, 1)); } CHECK(kept() == RKEPT && start(b, 272, 1, 1) == 256); b[0] = 102; CHECK(!start(b, 272, 1, 1));
    /* a refused request leaves the kept states alone; a failed copy ends the session */
    b[0] = RVOCAB; int32_t next; CHECK(linfer_resident_prefill(r, b, 700, 1, &next) == EINVAL && kept() == RKEPT); fail_copy = 700; b[0] = 102; CHECK(linfer_resident_prefill(r, b, 272, 1, &next) == EIO); fail_copy = 0; r->err[0] = 0;
    fresh_kept(); CHECK(allocs == frees); real = 0; free(r->dhist); r->dhist = NULL;
}

int main(void) {
    sampled();
    CHECK(!table(0) && !table(13)); for (int i = 1; i <= 15; ++i) CHECK(i == 13 || table(i)); /* 15: refused where 3 bits are not an option */

    int32_t p[150], next[RSTEP], d; float q; for (int i = 0; i < 150; ++i) p[i] = 10 + i;
    fresh(); reply[0] = 500;
    CHECK(!linfer_resident_prefill(r, p, 150, 1, next) && next[0] == 500 && r->len == 150 && r->npend == 0);
    /* chunks of 128 and 22, each followed by the drafter's warm-up with the tokens shifted by one */
    CHECK(nstep == 4 && steps[0].pos == 0 && steps[2].pos == 128 && steps[1].pos == 0 && steps[3].pos == 128);
    CHECK(sent_n[1] == 128 && sent[1][0] == 11 && sent[1][127] == 138 && sent_n[3] == 21 && sent[3][20] == 159 && r->mtpos == 149);
    /* first draft: the prompt's last state with the anchor, at the anchor's predecessor */
    reply[0] = 501; q = .75f; memcpy(reply + 1, &q, 4); q = 0;
    CHECK(!linfer_resident_draft(r, 500, &d, &q) && d == 501 && q == .75f && steps[nstep - 1].pos == 149 && sent[nsent - 1][0] == 500 && captures == 0);
    reply[0] = 502; CHECK(!linfer_resident_draft(r, 501, &d, &q) && steps[nstep - 1].pos == 150 && captures == 1);
    /* verify three tokens, keep two: positions, pending updates and the next drafter input follow the accepted length */
    int32_t c[3] = { 500, 501, 502 }; reply[0] = 501; reply[1] = 600; reply[2] = 601;
    CHECK(!linfer_resident_verify(r, c, 3, next, NULL) && next[1] == 600 && steps[nstep - 1].pos == 150 && steps[nstep - 1].np == 0);
    CHECK(linfer_resident_accept(r, 0) == EINVAL && linfer_resident_accept(r, 4) == EINVAL && !linfer_resident_accept(r, 2) && r->len == 152 && r->npend == 2);
    CHECK(linfer_resident_accept(r, 1) == EINVAL);
    CHECK(!linfer_resident_draft(r, 600, &d, &q) && sent_n[nsent - 1] == 2 && sent[nsent - 1][0] == 501 && sent[nsent - 1][1] == 600 && steps[nstep - 1].pos == 150);
    CHECK(!linfer_resident_draft(r, d, &d, &q) && steps[nstep - 1].pos == 152);
    /* the slot of a rejected token is reused */
    c[0] = 600; CHECK(!linfer_resident_verify(r, c, 1, next, NULL) && steps[nstep - 1].pos == 152 && steps[nstep - 1].np == 2 && r->hist[152] == 600 && r->hist[151] == 501);
    CHECK(!linfer_resident_accept(r, 1));
    /* Engram rows of the last step: 2-gram for heads 0-7, 3-gram for 8-15 */
    int32_t t = 601; CHECK(!linfer_resident_verify(r, &t, 1, next, NULL)); RSlot *h = r->slot + r->nslot - 1;
    uint64_t x2 = 601ull * 3 ^ 600ull * 5, x3 = x2 ^ 501ull * 7;
    CHECK(h->rows[3] == (int64_t)(x2 % 100 + 3000) && h->rows[9] == (int64_t)(x3 % 106 + 9000)); CHECK(!linfer_resident_accept(r, 1));
    /* 16 pending updates force one flush; a graph is recorded once per width; staging wraps only after a synchronization */
    int cap = captures, flushes = 0, pos = r->len;
    for (int i = 0; i < 100; ++i) {
        CHECK(!linfer_resident_verify(r, &t, 1, next, NULL)); RStep s = steps[nstep - 1];
        CHECK(s.pos == pos + i && s.np <= RPEND && s.flush == (s.np == RPEND)); flushes += s.flush; CHECK(!linfer_resident_accept(r, 1) && r->nslot <= RSLOTS);
    }
    CHECK(flushes >= 5 && captures == cap && r->ng <= 64);
    /* an open step, a stale drafter, bad tokens and the context limit are refused without a launch, and the session goes on */
    int before = launches; CHECK(linfer_resident_draft(r, 1, &d, &q) == EINVAL && strstr(r->bad, "behind") && launches == before);
    CHECK(!linfer_resident_verify(r, &t, 1, next, NULL) && !linfer_resident_accept(r, 1));
    fresh(); CHECK(!linfer_resident_prefill(r, p, 9, 0, next) && r->npend == 0 && !linfer_resident_verify(r, &t, 1, next, NULL));
    CHECK(linfer_resident_verify(r, &t, 1, next, NULL) == EINVAL && strstr(r->bad, "open") && !linfer_resident_accept(r, 1) && r->len == 10);
    fresh(); CHECK(!linfer_resident_prefill(r, p, 5, 0, next) && r->npend == 5); t = RVOCAB; CHECK(linfer_resident_verify(r, &t, 1, next, NULL) == EINVAL && strstr(r->bad, "range") && r->len == 5);
    CHECK(linfer_resident_verify(r, &t, 0, next, NULL) == EINVAL && linfer_resident_verify(r, &t, 9, next, NULL) == EINVAL);
    static int32_t big[RMAXPOS + 1]; t = 1; fresh(); CHECK(!linfer_resident_prefill(r, big, RMAXPOS, 1, next) && linfer_resident_verify(r, &t, 1, next, NULL) == EINVAL && linfer_resident_draft(r, 1, &d, &q) == EINVAL);
    fresh(); CHECK(linfer_resident_prefill(r, big, RMAXPOS + 1, 0, next) == EINVAL && strstr(r->bad, "2048") && !launches && !r->err[0]);
    CHECK(!linfer_resident_prefill(r, p, 5, 1, next) && !linfer_resident_draft(r, next[0], &d, &q) && !linfer_resident_verify(r, &t, 1, next, NULL)); /* a valid request follows */
    /* a driver error ends the session */
    fresh(); CHECK(!linfer_resident_prefill(r, p, 5, 0, next)); fail_launch = 700; t = 1; CHECK(linfer_resident_verify(r, &t, 1, next, NULL) == EIO && strstr(r->err, "700"));
    fail_launch = 0; CHECK(linfer_resident_prefill(r, p, 5, 0, next) == EIO);
#ifndef __SANITIZE_THREAD__ /* no threads here, and much memory */
    reuse(0); reuse(1); while (states) free(state[--states]);
#endif
    order(); parallel(); free(r->slot); free(r); puts("cuda resident host: ok"); return 0;
}
