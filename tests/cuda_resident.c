/* The host state machine of cuda/resident.h against a scripted driver: no GPU, no model.
   Covers container bounds, step positions, rejected drafts, staging reuse and sticky errors. */
#include "../cuda/resident.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__, #x, r ? r->err : ""); exit(1); } } while (0)
static LinferResident *r;
static RStep steps[4096];
static int32_t sent[4096][RCHUNK], sent_n[4096], reply[RSTEP];
static int nstep, nsent, syncs, launches, captures, fail_launch;

static int ok_ctx(void *c) { (void)c; return 0; }
static int ok_pop(void **c) { *c = NULL; return 0; }
static int m_alloc(Dev *p, size_t n) { void *q = NULL; if (posix_memalign(&q, 64, n)) return 2; *p = (Dev)(uintptr_t)q; return 0; }
static int m_set(Dev p, unsigned char v, size_t n) { (void)v; (void)n; return p ? 0 : 1; }
static int m_in(Dev d, const void *s, size_t n) { memcpy((void *)(uintptr_t)d, s, n); return 0; }
static int m_in_async(Dev d, const void *s, size_t n, void *q) {
    (void)q;
    if (d == r->st) memcpy(&steps[nstep++], s, n);
    if (d == r->tok) { memcpy(sent[nsent], s, n); sent_n[nsent++] = (int)(n / 4); }
    return 0;
}
static int m_out_async(void *d, Dev s, size_t n, void *q) { (void)s; (void)q; memcpy(d, reply, n); return 0; }
static int m_copy(Dev a, Dev b, size_t n, void *q) { (void)a; (void)b; (void)n; (void)q; return 0; }
static int m_launch(void *f, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned g, unsigned h, void *s, void **p, void **x) {
    (void)f; (void)a; (void)e; (void)g; (void)h; (void)s; (void)x;
    CHECK(b && c && d && p); ++launches; return fail_launch;
}
static int m_sync(void *s) { (void)s; ++syncs; return 0; }
static int m_begin(void *s, int mode) { (void)s; CHECK(mode == 2); ++captures; return 0; }
static int m_end(void *s, void **g) { (void)s; *g = &captures; return 0; }
static int m_inst(void **x, void *g, unsigned f) { (void)g; (void)f; *x = &captures; return 0; }
static int m_run(void *x, void *s) { (void)x; (void)s; return 0; }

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
    nstep = nsent = syncs = launches = captures = fail_launch = 0;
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

int main(void) {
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
    free(r->slot); free(r); puts("cuda resident host: ok"); return 0;
}
