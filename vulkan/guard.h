#ifndef LINFER_VULKAN_GUARD_H
#define LINFER_VULKAN_GUARD_H
// Memory and temperature rules of the resident Vulkan engine (SPEC_CARDS/VULKAN_RESIDENT.md). They read counters only.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { VG_FULL_MS = 150, VG_SOME_MS = 100, VG_AVAILABLE_MIB = 1500, VG_SWAP_PAGES = 64, VG_SWAP_SAMPLES = 25, VG_THERMAL = 3, VG_FEED_S = 20 };
typedef struct { // sampled every 0.2 s
    const char *proc;               // "/proc"
    double full[5], some[5]; long out; int n, swapping;
} VGuard;

static inline double v_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
// Not atol: with a new C library it becomes a symbol that Lean's bundled one lacks.
static inline long v_digits(const char *p) { long v = 0; while (*p == ' ' || *p == '\t') ++p; for (; *p >= '0' && *p <= '9'; ++p) v = 10 * v + (*p - '0'); return v; }
// Number after `key` at the start of a line of proc/file; -1 if absent.
static inline long v_counter(const VGuard *g, const char *file, const char *key) {
    char p[256], l[256]; long v = -1; size_t n = strlen(key); snprintf(p, sizeof p, "%s/%s", g->proc, file);
    FILE *f = fopen(p, "r"); if (!f) return -1;
    while (v < 0 && fgets(l, sizeof l, f)) if (!strncmp(l, key, n) && (l[n] == ':' || l[n] == ' ')) v = v_digits(l + n + 1);
    fclose(f); return v;
}
static inline double v_stall(const VGuard *g, const char *kind) { // total memory stall in ms, `some` or `full`; -1 if absent
    char p[256], l[256]; double v = -1; snprintf(p, sizeof p, "%s/pressure/memory", g->proc);
    FILE *f = fopen(p, "r"); if (!f) return -1;
    while (fgets(l, sizeof l, f)) { char *t = strstr(l, "total="); if (t && !strncmp(l, kind, 4)) v = atof(t + 6) * 1e-3; }
    fclose(f); return v;
}
static inline const char *v_guard_open(VGuard *g, const char *proc) {
    memset(g, 0, sizeof *g); g->proc = proc; g->out = v_counter(g, "vmstat", "pswpout");
    if (v_stall(g, "some") < 0 || v_stall(g, "full") < 0 || g->out < 0 || v_counter(g, "meminfo", "MemAvailable") < 0) return "memory pressure counters are not readable";
    return NULL;
}
// Reason to give the memory back, or NULL. `loading` relaxes the rules that a load always breaks.
static inline const char *v_guard_sample(VGuard *g, int loading) {
    double full = v_stall(g, "full"), some = v_stall(g, "some"); long out = v_counter(g, "vmstat", "pswpout"), mib = v_counter(g, "meminfo", "MemAvailable");
    if (full < 0 || some < 0 || out < 0 || mib < 0) return "memory pressure counters are not readable";
    int i = g->n % 5, old = g->n >= 5; double df = old ? full - g->full[i] : 0, ds = old ? some - g->some[i] : 0; // over the last second
    g->full[i] = full; g->some[i] = some; ++g->n; g->swapping = !loading && out - g->out > VG_SWAP_PAGES ? g->swapping + 1 : 0; g->out = out;
    if (df > VG_FULL_MS) return "memory pressure: every task stalled for over 150 ms in 1 s";
    if (loading) return NULL;
    if (ds > VG_SOME_MS) return "memory pressure: tasks stalled for over 100 ms in 1 s";
    if (mib / 1024 < VG_AVAILABLE_MIB) return "memory pressure: under 1500 MiB available";
    return g->swapping > VG_SWAP_SAMPLES ? "memory pressure: swapping out for over 5 s" : NULL;
}
// The feed is a file that another process rewrites every few seconds; its first number is the Android thermal status.
static inline const char *v_thermal(const char *feed) {
    struct stat s; int st = -1; FILE *f = fopen(feed, "r"); if (!f) return "the thermal status file is missing";
    int c = fgetc(f); if (c >= '0' && c <= '9') st = c - '0';
    c = fgetc(f); if (c >= '0' && c <= '9') st = -1; // one digit: the statuses are 0 to 6
    int bad = fstat(fileno(f), &s) != 0; fclose(f);
    if (bad || st < 0) return "the thermal status file is not readable";
    if (difftime(time(NULL), s.st_mtime) > VG_FEED_S) return "the thermal status is older than 20 s";
    return st >= VG_THERMAL ? "thermal status 3: let the device cool" : NULL;
}
// Wait until 0.4 s pass with under 1 ms of memory stall, 10 s at most.
static inline void v_settle(const VGuard *g) {
    double t0 = v_ms(), a = v_stall(g, "some");
    for (int quiet = 0; quiet < 4 && v_ms() - t0 < 10000;) { usleep(100000); double b = v_stall(g, "some"); quiet = b - a < 1 ? quiet + 1 : 0; a = b; }
}
// Free `mib` MiB before the GPU asks for them: touch anonymous memory in 4 MiB steps, slower when little is free, then unmap it.
// Reclaim then runs in the background and no other process sees a stall.
static inline const char *v_make_room(const VGuard *g, long mib) {
    const size_t step = 4u << 20, n = (size_t)mib / 4; double last = v_stall(g, "some");
    if (v_counter(g, "meminfo", "MemAvailable") / 1024 < mib + 1200) return "not enough memory available for this cache size";
    uint8_t *b = mmap(NULL, n * step, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); if (b == MAP_FAILED) return "out of address space";
    for (size_t i = 0; i < n && v_counter(g, "meminfo", "MemFree") / 1024 < mib + 300 - (long)i * 4; ++i) {
        for (size_t k = 0; k < step; k += 4096) ((volatile uint8_t *)b)[i * step + k] = 1;
        double p = v_stall(g, "some"); long mfree = v_counter(g, "meminfo", "MemFree") / 1024;
        usleep(p - last > 1 ? 500000 : mfree < 500 ? 60000 : mfree < 1000 ? 25000 : 3000); last = p;
    }
    munmap(b, n * step); return NULL;
}
#endif
