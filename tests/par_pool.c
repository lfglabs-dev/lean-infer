/* Stress the host worker pool: every thread index runs exactly once per call, on time. */
#include "../c/linfer_host_shim.c"
#include <assert.h>
typedef struct { uint32_t want, slow, nth, ran[LINFER_MAX_THREADS]; } Job;
static void body(const void *p, uint32_t tid, uint32_t nth) {
    Job *j = (Job *)(uintptr_t)p;
    if (j->slow) usleep(j->slow * (tid % 3u));
    if (tid == 0u) j->nth = nth;
    j->ran[tid]++;
}
static void *caller(void *arg) {
    uint32_t seed = (uint32_t)(uintptr_t)arg;
    for (uint32_t i = 0; i < 6000u; ++i) {
        seed = seed * 1664525u + 1013904223u;
        Job j = { .want = 1u + (seed >> 20) % 20u, .slow = (seed >> 8) % 97u == 0u ? 60u : 0u };
        par_run_ext(j.want, (seed >> 16) & 1u, body, &j);
        assert(j.nth >= 1u && j.nth <= j.want && j.nth <= LINFER_MAX_THREADS);
        for (uint32_t t = 0; t < LINFER_MAX_THREADS; ++t) assert(j.ran[t] == (t < j.nth));
        if ((seed >> 12) % 61u == 0u) usleep(40u + (seed >> 24)); /* land around the end of the spin */
    }
    return NULL;
}
int main(void) {
    pthread_t t[3];
    for (uintptr_t i = 0; i < 3u; ++i) assert(!pthread_create(&t[i], NULL, caller, (void *)(i + 1u)));
    for (int i = 0; i < 3; ++i) assert(!pthread_join(t[i], NULL));
    puts("par_pool PASS");
}
