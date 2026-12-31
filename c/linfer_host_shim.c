#ifndef __APPLE__
#define _GNU_SOURCE
#endif
#define _FILE_OFFSET_BITS 64
#include <lean/lean.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#include <linux/io_uring.h>
#define LINFER_HAS_IO_URING 1
#endif
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif
#if defined(__ARM_FEATURE_DOTPROD) || (defined(__linux__) && defined(HWCAP_ASIMDDP) && \
    (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)))
#define LINFER_ARM_DOT 1
static int g_use_dot;
#endif
#endif

#define LINFER_PAGE 4096u
#define LINFER_MAX_READ (1u << 20)
#define LINFER_MAX_BANKS 32u
#define LINFER_MAX_THREADS 16u

static lean_obj_res linfer_err(const char *what, int e) {
    char msg[128];
    snprintf(msg, sizeof msg, "linfer_host_shim: %s (errno %d)", what, e);
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

/* Apply the same cache policy to pack output, metadata and bank reads. */
static int open_uncached(const char *path, int flags) {
#if defined(__linux__) && defined(O_DIRECT)
    return open(path, flags | O_DIRECT | O_CLOEXEC, 0600);
#elif defined(__APPLE__)
    int fd = open(path, flags | O_CLOEXEC, 0600);
    if (fd >= 0 && fcntl(fd, F_NOCACHE, 1) == -1) {
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }
    return fd;
#else
    (void)path;
    (void)flags;
    errno = ENOTSUP;
    return -1;
#endif
}

LEAN_EXPORT lean_obj_res linfer_odirect_open(b_lean_obj_arg path) {
    if (strlen(lean_string_cstr(path)) + 1 != lean_string_size(path))
        return linfer_err("path contains a NUL byte", EINVAL);
    int fd = open_uncached(lean_string_cstr(path), O_RDONLY);
    if (fd < 0) return linfer_err("uncached open failed", errno);
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)fd));
}

LEAN_EXPORT lean_obj_res linfer_odirect_size(uint32_t fd) {
    struct stat st;
    if (fstat((int)fd, &st) != 0) return linfer_err("fstat failed", errno);
    if (st.st_size < 0) return linfer_err("negative file size", EINVAL);
    return lean_io_result_mk_ok(lean_box_uint64((uint64_t)st.st_size));
}

LEAN_EXPORT lean_obj_res linfer_odirect_pread(uint32_t fd, uint64_t off, size_t len) {
    if (len == 0 || len > LINFER_MAX_READ || len % LINFER_PAGE != 0 || off % LINFER_PAGE != 0)
        return linfer_err("misaligned or oversized O_DIRECT read", EINVAL);
    if (off > (uint64_t)INT64_MAX - len) return linfer_err("offset overflow", EOVERFLOW);
    void *bounce = NULL;
    int rc = posix_memalign(&bounce, LINFER_PAGE, len);
    if (rc != 0) return linfer_err("posix_memalign failed", rc);
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread((int)fd, (char *)bounce + done, len - done, (off_t)(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { int e = errno; free(bounce); return linfer_err("pread failed", e); }
        if (n == 0) { free(bounce); return linfer_err("short read (EOF)", EIO); }
        done += (size_t)n;
    }
    lean_object *ba = lean_alloc_sarray(1, len, len);
    memcpy(lean_sarray_cptr(ba), bounce, len);
    free(bounce);
    return lean_io_result_mk_ok(ba);
}

LEAN_EXPORT lean_obj_res linfer_odirect_open_rw(b_lean_obj_arg path) {
    const char *s = lean_string_cstr(path);
    size_t n = strlen(s);
    if (n == 0) return linfer_err("empty path", EINVAL);
    if (n + 1 != lean_string_size(path))
        return linfer_err("path contains a NUL byte", EINVAL);
    int fd = open_uncached(s, O_RDWR | O_CREAT);
    if (fd < 0) return linfer_err("uncached open failed", errno);
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)fd));
}

LEAN_EXPORT lean_obj_res linfer_odirect_pwrite(uint32_t fd, uint64_t off, b_lean_obj_arg data) {
    if (!lean_is_sarray(data)) return linfer_err("pwrite data is not a ByteArray", EINVAL);
    size_t len = lean_sarray_size(data);
    if (len == 0 || len % LINFER_PAGE != 0 || off % LINFER_PAGE != 0)
        return linfer_err("misaligned or empty O_DIRECT write", EINVAL);
    if (off > (uint64_t)INT64_MAX - len) return linfer_err("offset overflow", EOVERFLOW);
    void *bounce = NULL;
    int rc = posix_memalign(&bounce, LINFER_PAGE, len);
    if (rc != 0) return linfer_err("posix_memalign failed", rc);
    memcpy(bounce, lean_sarray_cptr(data), len);
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite((int)fd, (char *)bounce + done, len - done, (off_t)(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { int e = errno; free(bounce); return linfer_err("pwrite failed", e); }
        if (n == 0) { free(bounce); return linfer_err("short write", EIO); }
        done += (size_t)n;
    }
    free(bounce);
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_odirect_close(uint32_t fd) {
    if (close((int)fd) != 0) return linfer_err("close failed", errno);
    return lean_io_result_mk_ok(lean_box(0));
}

/* === Persistent Host POSIX Worker Pool (zero per-call thread creation) === */
typedef void (*linfer_par_fn)(const void *ctx, uint32_t tid, uint32_t nth);
static pthread_mutex_t g_par_call_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_par_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_par_work_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_par_io_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_par_done_cv = PTHREAD_COND_INITIALIZER;
static pthread_t g_par_tids[LINFER_MAX_THREADS];
static uint32_t g_par_init, g_par_workers, g_par_cpu_workers, g_par_ready;
/* A job word holds a sequence number and the thread count. A worker whose tid is below the count
   takes part, and the caller waits for it, so g_par_fn and g_par_ctx stay fixed while it runs. */
static uint64_t g_par_job, g_par_io_job;
_Static_assert(LINFER_MAX_THREADS <= 255, "thread count must fit the low byte of a job word");
static uint32_t g_par_rem, g_par_sleepers, g_par_caller_sleeps;
static linfer_par_fn g_par_fn;
static const void *g_par_ctx;

/* Sleeping and waking a thread costs more than a small matrix product, and the runtime issues
   hundreds of those per token. CPU workers and the caller poll this long before they sleep. */
#define LINFER_PAR_SPIN_NS 50000
static inline void par_relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("isb");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

static int64_t par_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static uint64_t par_next_job(const uint64_t *slot, uint32_t nth) {
    return ((__atomic_load_n(slot, __ATOMIC_RELAXED) >> 8) + 1u) << 8 | nth;
}

static void par_finish(void) {
    if (__atomic_sub_fetch(&g_par_rem, 1u, __ATOMIC_ACQ_REL) != 0u) return;
    pthread_mutex_lock(&g_par_mu);
    if (g_par_caller_sleeps) pthread_cond_signal(&g_par_done_cv);
    pthread_mutex_unlock(&g_par_mu);
}

static void *par_worker_loop(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    pthread_mutex_lock(&g_par_mu);
    int is_io = tid > g_par_cpu_workers;
    uint64_t *slot = is_io ? &g_par_io_job : &g_par_job, seen = 0u;
    if (++g_par_ready == g_par_workers) pthread_cond_signal(&g_par_done_cv);
    pthread_mutex_unlock(&g_par_mu);
    for (;;) {
        uint64_t job = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
        if (job == seen && !is_io) {
            int64_t end = par_now_ns() + LINFER_PAR_SPIN_NS;
            do {
                for (int k = 0; k < 16 && job == seen; ++k) {
                    par_relax();
                    job = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
                }
                if (job == seen) sched_yield(); /* another pool thread may need this core */
            } while (job == seen && par_now_ns() < end);
        }
        if (job == seen) {
            pthread_mutex_lock(&g_par_mu);
            if (!is_io) g_par_sleepers++;
            while ((job = __atomic_load_n(slot, __ATOMIC_ACQUIRE)) == seen)
                pthread_cond_wait(is_io ? &g_par_io_cv : &g_par_work_cv, &g_par_mu);
            if (!is_io) g_par_sleepers--;
            pthread_mutex_unlock(&g_par_mu);
        }
        seen = job;
        uint32_t nth = (uint32_t)(job & 255u);
        if (tid >= nth) continue;
        g_par_fn(g_par_ctx, tid, nth);
        par_finish();
    }
    return NULL;
}

static uint32_t par_hw_threads(void) {
    long n = 0;
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) n = CPU_COUNT(&set);
#endif
    if (n < 1) n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 1) return 1u;
    return (n > (long)LINFER_MAX_THREADS) ? LINFER_MAX_THREADS : (uint32_t)n;
}

static void par_run_ext(uint32_t want_nth, int allow_io, linfer_par_fn fn, const void *ctx) {
    uint32_t cpu_hw = par_hw_threads();
    uint32_t cap = allow_io ? LINFER_MAX_THREADS : cpu_hw;
    if (want_nth <= 1u || cap <= 1u) { fn(ctx, 0u, 1u); return; }
    if (want_nth > cap) want_nth = cap;
    pthread_mutex_lock(&g_par_call_mu);
    pthread_mutex_lock(&g_par_mu);
    if (!g_par_init) {
        g_par_cpu_workers = (cpu_hw > 1u) ? (cpu_hw - 1u) : 0u;
        uint32_t spawned = 0u;
        for (uint32_t t = 1u; t < LINFER_MAX_THREADS; t++) {
            if (pthread_create(&g_par_tids[t], NULL, par_worker_loop, (void *)(uintptr_t)(spawned + 1u)) == 0)
                spawned++;
            else break;
        }
        g_par_workers = spawned;
        if (g_par_cpu_workers > spawned) g_par_cpu_workers = spawned;
        while (g_par_ready < spawned) pthread_cond_wait(&g_par_done_cv, &g_par_mu);
        g_par_init = 1u;
    }
    uint32_t avail = allow_io ? (g_par_workers + 1u) : (g_par_cpu_workers + 1u);
    uint32_t nth = (want_nth <= avail) ? want_nth : avail;
    if (nth <= 1u) {
        pthread_mutex_unlock(&g_par_mu);
        pthread_mutex_unlock(&g_par_call_mu);
        fn(ctx, 0u, 1u);
        return;
    }
    int wake_io = nth > g_par_cpu_workers + 1u;
    g_par_fn = fn;
    g_par_ctx = ctx;
    __atomic_store_n(&g_par_rem, nth - 1u, __ATOMIC_RELAXED);
    /* Published under the mutex, so a worker about to sleep cannot miss it. */
    __atomic_store_n(&g_par_job, par_next_job(&g_par_job, nth), __ATOMIC_RELEASE);
    if (g_par_sleepers) pthread_cond_broadcast(&g_par_work_cv);
    if (wake_io) {
        __atomic_store_n(&g_par_io_job, par_next_job(&g_par_io_job, nth), __ATOMIC_RELEASE);
        pthread_cond_broadcast(&g_par_io_cv);
    }
    pthread_mutex_unlock(&g_par_mu);
    fn(ctx, 0u, nth);
    if (__atomic_load_n(&g_par_rem, __ATOMIC_ACQUIRE) != 0u) {
        int64_t end = par_now_ns() + LINFER_PAR_SPIN_NS;
        do {
            for (int k = 0; k < 16 && __atomic_load_n(&g_par_rem, __ATOMIC_ACQUIRE) != 0u; ++k) par_relax();
            if (__atomic_load_n(&g_par_rem, __ATOMIC_ACQUIRE) != 0u) sched_yield();
        } while (__atomic_load_n(&g_par_rem, __ATOMIC_ACQUIRE) != 0u && par_now_ns() < end);
        if (__atomic_load_n(&g_par_rem, __ATOMIC_ACQUIRE) != 0u) {
            pthread_mutex_lock(&g_par_mu);
            g_par_caller_sleeps = 1u;
            while (__atomic_load_n(&g_par_rem, __ATOMIC_ACQUIRE) != 0u) pthread_cond_wait(&g_par_done_cv, &g_par_mu);
            g_par_caller_sleeps = 0u;
            pthread_mutex_unlock(&g_par_mu);
        }
    }
    pthread_mutex_unlock(&g_par_call_mu);
}

static void par_run(uint32_t want_nth, linfer_par_fn fn, const void *ctx) {
    par_run_ext(want_nth, 0, fn, ctx);
}

/* === Host FastRPC: dlopen("libcdsprpc.so") === */
#include "linfer_bridge.h"
typedef int (*cdsp_session_fn)(uint32_t, void *, uint32_t);
typedef int (*cdsp_open_fn)(const char *, uint64_t *);
typedef int (*cdsp_close_fn)(uint64_t);
typedef void (*rpcmem_init_fn)(void);
typedef void *(*rpcmem_alloc_fn)(int, uint32_t, int);
typedef void (*rpcmem_free_fn)(void *);
typedef int (*rpcmem_to_fd_fn)(void *);
_Static_assert(sizeof(void *) == 8 && sizeof(size_t) == 8, "64-bit host required");
static pthread_mutex_t g_cdsp_mu = PTHREAD_MUTEX_INITIALIZER;
static void *g_cdsp;
static cdsp_session_fn g_session; static cdsp_open_fn g_open;
static cdsp_invoke_fn g_invoke; static cdsp_close_fn g_close;
static rpcmem_alloc_fn g_rpcmem_alloc; static rpcmem_free_fn g_rpcmem_free;
static rpcmem_to_fd_fn g_rpcmem_to_fd;
static cdsp_mem_map_fn g_mem_map; static cdsp_mem_unmap_fn g_mem_unmap;

#if defined(__linux__)
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
static void linfer_dmabuf_sync_write_end(int fd) {
    if (fd < 0) return;
    struct dma_buf_sync s = { .flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE };
    (void)ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}
#else
static void linfer_dmabuf_sync_write_end(int fd) { (void)fd; }
#endif

#include "linfer_backend.h"
#include "linfer_backend_cpu.h"
#include "linfer_backend_cdsp.h"
#include "linfer_backend_cuda.h"
#include "linfer_backend_amx.h"
#include "linfer_backend_ane.h"
#include "linfer_backend_gpu.h"

static pthread_mutex_t rpc_mu = PTHREAD_MUTEX_INITIALIZER;
static const char *bridge_path;
static struct {
    uint8_t *base;
    uint64_t handle;
    uint64_t dsp_va;
    uint32_t bytes;
    int fd;
    uint8_t kind; /* 0 = none, 1 = remote_mem_map */
} native_maps[BR_SLOTS];

static uint32_t cdsp_m_threshold(void) {
    const char *env = getenv("LINFER_CDSP_M_THRESHOLD");
    if (!env || !env[0]) return 4u;
    uint32_t v = 0u;
    for (const char *p = env; *p; ++p) {
        if (*p < '0' || *p > '9') return 4u;
        v = v * 10u + (uint32_t)(*p - '0');
        if (v > 4096u) return 4u;
    }
    return (v < 1u) ? 4u : v;
}

static void native_map_bank(uint64_t handle, uint8_t *base, uint32_t bytes) {
    if (bridge_path || !handle || !base || bytes <= BR_EXTRA || !g_invoke || !g_rpcmem_to_fd) return;
    int fd = g_rpcmem_to_fd(base);
    if (fd < 0) return;
    linfer_dmabuf_sync_write_end(fd);
    if (!g_mem_map || !g_mem_unmap) return;
    pthread_mutex_lock(&rpc_mu);
    for (unsigned i = 0; i < BR_SLOTS; ++i) {
        if (native_maps[i].base) continue;
        uint64_t va = 0;
        if (!g_mem_map(CDSP_DOMAIN_ID, fd, 0, (uint64_t)(uintptr_t)base, bytes, &va) && va) {
            if (!bridge_register_bank(g_invoke, handle, i, va + BR_CTRL, bytes - BR_EXTRA)) {
                native_maps[i].base = base;
                native_maps[i].handle = handle;
                native_maps[i].dsp_va = va;
                native_maps[i].bytes = bytes;
                native_maps[i].fd = fd;
                native_maps[i].kind = 1;
            } else {
                g_mem_unmap(CDSP_DOMAIN_ID, va, bytes);
            }
        }
        break;
    }
    pthread_mutex_unlock(&rpc_mu);
}

static void native_unmap_bank(uint8_t *base) {
    if (bridge_path || !base) return;
    pthread_mutex_lock(&rpc_mu);
    for (unsigned i = 0; i < BR_SLOTS; ++i) {
        if (native_maps[i].base != base) continue;
        if (g_invoke && native_maps[i].handle)
            bridge_register_bank(g_invoke, native_maps[i].handle, i, 0, 0);
        if (native_maps[i].kind == 1 && g_mem_unmap)
            g_mem_unmap(CDSP_DOMAIN_ID, native_maps[i].dsp_va, native_maps[i].bytes);
        memset(&native_maps[i], 0, sizeof(native_maps[i]));
        break;
    }
    pthread_mutex_unlock(&rpc_mu);
}

/* Caller holds rpc_mu. */
static int native_step_bank_locked(uint64_t handle, uint8_t *base, uint32_t bytes) {
    for (unsigned i = 0; i < BR_SLOTS; ++i) {
        if (native_maps[i].base == base && native_maps[i].handle == handle && native_maps[i].kind)
            return bridge_step_mapped(g_invoke, handle, i, base, bytes);
    }
    return bridge_step(g_invoke, handle, base, bytes);
}
#if defined(__GLIBC__) && defined(__linux__)
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
extern char **environ;
static int bridge_sock = -1;
static pid_t bridge_pid;
static uint64_t bridge_handle;
static uint8_t *maps[BR_SLOTS];
static uint32_t lengths[BR_SLOTS];
static int map_fds[BR_SLOTS];

/* rpc_mu serializes allocation, invocation, release and session teardown. */
static void bridge_stop(void) {
    if (bridge_sock >= 0) close(bridge_sock);
    bridge_sock = -1;
    if (bridge_pid > 0) {
        while (waitpid(bridge_pid, NULL, 0) < 0 && errno == EINTR) {}
        bridge_pid = 0;
    }
    bridge_handle = 0;
}

static int exchange(BridgeMsg *m, int *out_fd) {
    uint32_t op = m->op, slot = m->slot;
    m->handle = bridge_handle;
    ssize_t n;
    do n = send(bridge_sock, m, sizeof(*m), MSG_NOSIGNAL); while (n < 0 && errno == EINTR);
    if (n != sizeof(*m)) return -EPIPE;
    struct iovec io = {m, sizeof(*m)};
    union { struct cmsghdr align; char data[CMSG_SPACE(sizeof(int))]; } buf;
    struct msghdr hdr = {.msg_iov = &io, .msg_iovlen = 1,
                         .msg_control = buf.data, .msg_controllen = sizeof(buf)};
    do n = recvmsg(bridge_sock, &hdr, MSG_CMSG_CLOEXEC); while (n < 0 && errno == EINTR);
    if (n <= 0) return -EPIPE;
    int fd = -1, bad = hdr.msg_flags & (MSG_TRUNC | MSG_CTRUNC);
    for (struct cmsghdr *c = CMSG_FIRSTHDR(&hdr); c; c = CMSG_NXTHDR(&hdr, c)) {
        if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) { bad = 1; continue; }
        if (c->cmsg_len < CMSG_LEN(0) ||
            c->cmsg_len > (size_t)(buf.data + hdr.msg_controllen - (char *)c)) { bad = 1; break; }
        size_t count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        for (size_t j = 0; j < count; ++j) {
            int got;
            memcpy(&got, CMSG_DATA(c) + j * sizeof(int), sizeof(int));
            if (fd >= 0) { close(got); bad = 1; } else fd = got;
        }
    }
    if (bad || n != sizeof(*m) || op != m->op || slot != m->slot ||
        (op != BR_OPEN && m->handle != bridge_handle) ||
        ((fd >= 0) != (out_fd && !m->rc))) {
        if (fd >= 0) close(fd);
        return -EPROTO;
    }
    if (out_fd) *out_fd = fd;
    return m->rc;
}

static int bridge_open(const char *uri, uint64_t *h) {
    BridgeMsg m = {.op = BR_OPEN};
    if (strlen(uri) >= sizeof(m.uri)) return -EINVAL;
    strcpy(m.uri, uri);
    pthread_mutex_lock(&rpc_mu);
    int pair[2], rc = -EBUSY;
    if (bridge_sock >= 0) goto done;
    if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair)) { rc = -errno; goto done; }
    posix_spawn_file_actions_t actions;
    rc = posix_spawn_file_actions_init(&actions);
    if (!rc) {
        rc = posix_spawn_file_actions_adddup2(&actions, pair[1], 3);
        int (*close_from)(posix_spawn_file_actions_t *, int) =
            dlsym(RTLD_DEFAULT, "posix_spawn_file_actions_addclosefrom_np");
        if (!rc) rc = close_from ? close_from(&actions, 4) : ENOSYS;
        char *args[] = {"/system/bin/linker64", (char *)bridge_path, NULL};
        pid_t pid;
        if (!rc) rc = posix_spawn(&pid, args[0], &actions, NULL, args, environ);
        if (!rc) bridge_pid = pid;
        posix_spawn_file_actions_destroy(&actions);
    }
    close(pair[1]);
    if (rc) { close(pair[0]); goto done; }
    bridge_sock = pair[0];
    rc = exchange(&m, NULL);
    if (!rc && !m.handle) rc = -EPROTO;
    if (rc) bridge_stop();
    else *h = bridge_handle = m.handle;
done:
    pthread_mutex_unlock(&rpc_mu);
    return rc;
}

static int bridge_close(uint64_t h) {
    pthread_mutex_lock(&rpc_mu);
    int rc = -EINVAL;
    if (h && h == bridge_handle) {
        for (unsigned i = 0; i < BR_SLOTS; ++i)
            if (maps[i]) { rc = -EBUSY; goto done; }
        BridgeMsg m = {.op = BR_CLOSE};
        rc = exchange(&m, NULL);
        bridge_stop();
    }
done:
    pthread_mutex_unlock(&rpc_mu);
    return rc;
}

static int bridge_invoke(uint64_t h, uint32_t sc, cdsp_arg *a) {
    pthread_mutex_lock(&rpc_mu);
    int rc = -EINVAL;
    if (h && h == bridge_handle && sc == 0x100u) {
        BridgeMsg m = {.op = BR_PROBE};
        rc = exchange(&m, NULL);
        if (!rc) memcpy(a[0].buf.pv, m.probe, sizeof(m.probe));
    }
    pthread_mutex_unlock(&rpc_mu);
    return rc;
}

static void *bridge_alloc(int heap, uint32_t flags, int bytes) {
    (void)heap; (void)flags;
    pthread_mutex_lock(&rpc_mu);
    void *ptr = NULL;
    for (unsigned i = 0; i < BR_SLOTS && bridge_handle; ++i) {
        if (maps[i]) continue;
        BridgeMsg m = {.op = BR_ALLOC, .slot = i, .bytes = bytes};
        int fd;
        if (exchange(&m, &fd)) break;
        void *base = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) {
            close(fd);
            m.op = BR_FREE;
            exchange(&m, NULL);
        } else {
            ptr = maps[i] = base;
            lengths[i] = bytes;
            map_fds[i] = fd;
        }
        break;
    }
    pthread_mutex_unlock(&rpc_mu);
    return ptr;
}

static void bridge_map_bank(void *ptr) {
    if (!bridge_path || !ptr) return;
    pthread_mutex_lock(&rpc_mu);
    for (unsigned i = 0; i < BR_SLOTS; ++i) {
        if (maps[i] != ptr) continue;
        if (map_fds[i] >= 0) linfer_dmabuf_sync_write_end(map_fds[i]);
        BridgeMsg m = {.op = BR_MAP, .slot = i};
        (void)exchange(&m, NULL);
        break;
    }
    pthread_mutex_unlock(&rpc_mu);
}

static void bridge_free(void *ptr) {
    pthread_mutex_lock(&rpc_mu);
    for (unsigned i = 0; i < BR_SLOTS; ++i) {
        if (maps[i] != ptr) continue;
        munmap(ptr, lengths[i]);
        if (map_fds[i] >= 0) close(map_fds[i]);
        map_fds[i] = -1;
        maps[i] = NULL;
        BridgeMsg m = {.op = BR_FREE, .slot = i};
        exchange(&m, NULL);
        break;
    }
    pthread_mutex_unlock(&rpc_mu);
}
#else
static void bridge_map_bank(void *ptr) { (void)ptr; }
#endif

/* One preposted Method 2 command per strip. The DSP acknowledges before return. */
static int rpc_strip(uint64_t h, uint8_t *weights, uint32_t aligned_bytes, uint32_t off,
                     const uint32_t meta[4], uint32_t batch, uint32_t cols, uint32_t rows,
                     uint32_t copy_rows, const float *x, float *y) {
    if (!batch || batch > 8 || !cols || cols > meta[2] || !copy_rows ||
        copy_rows > rows || copy_rows > meta[1] ||
        meta[1] > BR_VECTOR / sizeof(float) / batch ||
        meta[2] > BR_VECTOR / sizeof(float) / batch) return -EINVAL;
    uint8_t *base = weights - BR_CTRL;
    DoorbellState *db = (DoorbellState *)base;
    pthread_mutex_lock(&rpc_mu);
    uint32_t seq = db->done_seq + 1;
    db->magic = 0x4C494E46u;
    db->cmd = batch == 1 ? 1 : 2;
    db->pad[0] = batch; db->pad[1] = 0;
    db->fmt = meta[0]; db->rows = meta[1]; db->cols = meta[2]; db->had_block = meta[3];
    db->w_off = off; db->x_off = aligned_bytes; db->y_off = aligned_bytes + BR_VECTOR;
    for (uint32_t m = 0; m < batch; ++m) {
        uint8_t *dst = weights + aligned_bytes + m * meta[2] * sizeof(float);
        memcpy(dst, x + (size_t)m * cols, cols * sizeof(float));
        memset(dst + cols * sizeof(float), 0, (meta[2] - cols) * sizeof(float));
    }
    __atomic_store_n(&db->seq, seq, __ATOMIC_RELEASE);
    int rc = -EINVAL;
#if defined(__GLIBC__) && defined(__linux__)
    if (bridge_path) {
        for (unsigned i = 0; i < BR_SLOTS; ++i) {
            if (maps[i] != base || h != bridge_handle) continue;
            BridgeMsg m = {.op = BR_STEP, .slot = i};
            rc = exchange(&m, NULL);
            break;
        }
    } else
#endif
    rc = native_step_bank_locked(h, base, aligned_bytes + BR_EXTRA);
    if (!rc && __atomic_load_n(&db->done_seq, __ATOMIC_ACQUIRE) != seq) rc = -EIO;
    if (!rc) rc = (int)db->rc;
    if (!rc) {
        for (uint32_t m = 0; m < batch; ++m) {
            const uint8_t *src = weights + aligned_bytes + BR_VECTOR + m * meta[1] * sizeof(float);
            memcpy(y + (size_t)m * rows, src, copy_rows * sizeof(float));
        }
    }
    pthread_mutex_unlock(&rpc_mu);
    return rc;
}

/* Caller holds a bank lease and checked the full weight and activation spans.
   Keep the existing rpcmem layout, including both 256 KiB vector windows. */
static int rpc_projection(uint64_t h, uint8_t *weights, uint32_t aligned_bytes, uint32_t offset,
                          uint32_t fmt, uint32_t had, uint32_t tokens, uint32_t rows, uint32_t cols,
                          uint32_t max_batch, const float *x, float *y) {
    if (!tokens || tokens > 4096u || !rows || rows > 300000u || !cols || cols > 65536u ||
        aligned_bytes > BR_LIMIT - BR_EXTRA) return -EINVAL;
    uint32_t pc = (cols + 63u) & ~63u, pr = (rows + 63u) & ~63u;
    if (!max_batch || max_batch > 8u || fmt > 3u) return -EINVAL;
    uint32_t limit = (BR_VECTOR / sizeof(float)) / pc;
    if (limit > max_batch) limit = max_batch;
    uint32_t bits = fmt == 0 ? 8u : 5u - fmt;
    uint32_t tile_row = (pc / 64u) * (512u * bits + 128u);
    if ((uint64_t)offset + (uint64_t)(pr / 64u) * tile_row > aligned_bytes) return -EINVAL;
    for (uint32_t m = 0; m < tokens; ) {
        uint32_t mb = tokens - m < limit ? tokens - m : limit;
        uint32_t strip = ((BR_VECTOR / sizeof(float)) / mb) & ~63u;
        for (uint32_t r = 0; r < pr; r += strip) {
            uint32_t sr = pr - r < strip ? pr - r : strip;
            uint32_t meta[4] = { fmt, sr, pc, had };
            uint32_t count = rows - r < sr ? rows - r : sr;
            int rc = rpc_strip(h, weights, aligned_bytes, offset + (r / 64u) * tile_row,
                               meta, mb, cols, rows, count, x + (size_t)m * cols,
                               y + (size_t)m * rows + r);
            if (rc) return rc;
        }
        m += mb;
    }
    return 0;
}

static lean_obj_res cdsp_miss(void) {
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string("libcdsprpc.so unavailable")));
}

static int cdsp_bind(void) {
    if (__atomic_load_n(&g_cdsp, __ATOMIC_ACQUIRE)) return 0;
    pthread_mutex_lock(&g_cdsp_mu);
    int ok = 0;
    if (!__atomic_load_n(&g_cdsp, __ATOMIC_RELAXED)) {
#if defined(__GLIBC__) && defined(__linux__)
        const char *path = getenv("LINFER_CDSP_BIONIC");
        if (path && path[0] == '/') {
            bridge_path = strdup(path);
            if (!bridge_path) { pthread_mutex_unlock(&g_cdsp_mu); return -1; }
            g_open = bridge_open; g_close = bridge_close; g_invoke = bridge_invoke;
            g_rpcmem_alloc = bridge_alloc; g_rpcmem_free = bridge_free;
            __atomic_store_n(&g_cdsp, &bridge_sock, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&g_cdsp_mu);
            return 0;
        }
#endif
        void *so = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
        if (!so) { ok = -1; }
        else {
            cdsp_session_fn f_sess = (cdsp_session_fn)dlsym(so, "remote_session_control");
            cdsp_open_fn f_open = (cdsp_open_fn)dlsym(so, "remote_handle64_open");
            cdsp_invoke_fn f_inv = (cdsp_invoke_fn)dlsym(so, "remote_handle64_invoke");
            cdsp_close_fn f_close = (cdsp_close_fn)dlsym(so, "remote_handle64_close");
            if (!f_sess || !f_open || !f_inv || !f_close) { dlclose(so); ok = -1; }
            else {
                g_session = f_sess; g_open = f_open; g_invoke = f_inv; g_close = f_close;
                rpcmem_init_fn f_rinit = (rpcmem_init_fn)dlsym(so, "rpcmem_init");
                if (f_rinit) f_rinit();
                g_rpcmem_alloc = (rpcmem_alloc_fn)dlsym(so, "rpcmem_alloc");
                g_rpcmem_free = (rpcmem_free_fn)dlsym(so, "rpcmem_free");
                g_rpcmem_to_fd = (rpcmem_to_fd_fn)dlsym(so, "rpcmem_to_fd");
                g_mem_map = (cdsp_mem_map_fn)dlsym(so, "remote_mem_map");
                g_mem_unmap = (cdsp_mem_unmap_fn)dlsym(so, "remote_mem_unmap");
                __atomic_store_n(&g_cdsp, so, __ATOMIC_RELEASE);
            }
        }
    }
    pthread_mutex_unlock(&g_cdsp_mu);
    return ok;
}

static lean_obj_res cdsp_rc(int rc) {
    char msg[64]; snprintf(msg, sizeof msg, "linfer_cdsp: rc %d", rc);
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

LEAN_EXPORT lean_obj_res linfer_cdsp_open(b_lean_obj_arg uri_obj) {
    const char *uri = lean_string_cstr(uri_obj);
    size_t n = strlen(uri);
    if (n == 0) return linfer_err("empty CDSP URI", EINVAL);
    if (n + 1 != lean_string_size(uri_obj)) return linfer_err("CDSP URI contains a NUL byte", EINVAL);
    if (cdsp_bind() != 0) return cdsp_miss();
    struct { int d; int e; } req = {3, 1};
    int rc = bridge_path ? 0 : g_session(2, &req, 8);
    if (rc) return cdsp_rc(rc);
    uint64_t h64 = 0;
    if ((rc = g_open(uri, &h64))) return cdsp_rc(rc);
    return lean_io_result_mk_ok(lean_box_uint64(h64));
}

LEAN_EXPORT lean_obj_res linfer_cdsp_probe(uint64_t h64) {
    if (cdsp_bind() != 0) return cdsp_miss();
    uint32_t out[8] = {0}; cdsp_arg pra[1]; memset(pra, 0, sizeof pra);
    pra[0].buf.pv = out; pra[0].buf.nLen = sizeof out;
    int rc = g_invoke(h64, (0u << 24) | (0u << 16) | (1u << 8), pra);
    if (rc) return cdsp_rc(rc);
    lean_object *ba = lean_alloc_sarray(1, 32, 32);
    memcpy(lean_sarray_cptr(ba), out, 32);
    return lean_io_result_mk_ok(ba);
}

LEAN_EXPORT lean_obj_res linfer_cdsp_gemv(uint64_t h64, uint32_t fmt, uint32_t rows, uint32_t cols, uint32_t had_block, b_lean_obj_arg w_obj, b_lean_obj_arg x_obj) {
    if (!lean_is_sarray(w_obj) || !lean_is_sarray(x_obj))
        return linfer_err("gemv buffer is not a ByteArray", EINVAL);
    if (!rows || rows > 65536u || (rows & 63u)) return linfer_err("gemv rows rejected", EINVAL);
    uint64_t y_bytes = (uint64_t)rows * 4u;
    if (y_bytes > SIZE_MAX) return linfer_err("gemv y overflow", EOVERFLOW);
    if (cdsp_bind() != 0) return cdsp_miss();
    uint32_t meta[4] = {fmt, rows, cols, had_block}; uint64_t ticks = 0;
    lean_object *y = lean_alloc_sarray(1, (size_t)y_bytes, (size_t)y_bytes);
    memset(lean_sarray_cptr(y), 0, (size_t)y_bytes);
    cdsp_arg pra[5]; memset(pra, 0, sizeof pra);
    pra[0].buf.pv = meta; pra[0].buf.nLen = sizeof meta;
    pra[1].buf.pv = lean_sarray_cptr(w_obj); pra[1].buf.nLen = lean_sarray_size(w_obj);
    pra[2].buf.pv = lean_sarray_cptr(x_obj); pra[2].buf.nLen = lean_sarray_size(x_obj);
    pra[3].buf.pv = lean_sarray_cptr(y); pra[3].buf.nLen = (size_t)y_bytes;
    pra[4].buf.pv = &ticks; pra[4].buf.nLen = sizeof ticks;
    int rc = g_invoke(h64, (1u << 24) | (3u << 16) | (2u << 8), pra);
    if (rc) { lean_dec_ref(y); return cdsp_rc(rc); }
    return lean_io_result_mk_ok(y);
}

/* === O_DIRECT VA-Bank Table & Super-Tile GEMM === */
typedef struct ExpertCache ExpertCache;
typedef struct {
    int in_use, closing, paged, is_rpcmem, fd;
    uint32_t gen, active_ops;
    uint8_t *ptr;
    uint64_t file_off, byte_len, file_size;
    ExpertCache *cache;
} LinferBank;

static pthread_mutex_t g_bank_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_bank_cv = PTHREAD_COND_INITIALIZER;
static LinferBank g_banks[LINFER_MAX_BANKS];

static LinferBank *bank_acquire(uint64_t hid) {
    if ((hid >> 48) != 0u) return NULL;
    uint32_t slot = (uint32_t)(hid & 0xFFFFu), gen = (uint32_t)(hid >> 16);
    if (slot == 0u || slot > LINFER_MAX_BANKS) return NULL;
    pthread_mutex_lock(&g_bank_mu);
    LinferBank *b = &g_banks[slot - 1u];
    if (!b->in_use || b->closing || b->gen != gen) { pthread_mutex_unlock(&g_bank_mu); return NULL; }
    b->active_ops++;
    pthread_mutex_unlock(&g_bank_mu);
    return b;
}

static void bank_release(LinferBank *b) {
    pthread_mutex_lock(&g_bank_mu);
    if (--b->active_ops == 0u && b->closing) pthread_cond_broadcast(&g_bank_cv);
    pthread_mutex_unlock(&g_bank_mu);
}

/* Owner bank leases pin the mapping. g_bank_mu guards metadata only, never
   weight I/O or GEMMs. An exclusive busy slot pins both projections. */
typedef struct {
    const LinferBank *down;
    uint32_t gen, busy, freq;
    uint64_t gu_off, dn_off, recent;
} ExpertSlot;

struct ExpertCache {
    uint64_t stats[7]; /* capacity, hits, admissions, evictions, bypasses, saved bytes, mapped bytes */
    uint64_t clock, gu_bytes, dn_bytes;
    size_t payload, stride, dn_start;
    ExpertSlot slots[];
};

static int cache_free_locked(LinferBank *b) {
    if (b->cache && munmap(b->cache, (size_t)b->cache->stats[6])) return errno;
    b->cache = NULL;
    return 0;
}

static int cache_set_locked(LinferBank *b, uint64_t budget, uint64_t gu, uint64_t dn, uint64_t *used) {
    *used = 0;
    if (b->active_ops != 1 || b->closing) return EBUSY;
    if (!budget) return cache_free_locked(b);
    if (b->cache) return EBUSY;
    if (!b->paged || !gu || !dn || gu > b->byte_len || budget > PTRDIFF_MAX) return EINVAL;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || page % LINFER_PAGE) return ENOTSUP;
    budget -= budget % (uint64_t)page;
    if (gu > budget || dn > budget - gu || budget <= sizeof(ExpertCache)) return 0;
    uint64_t align = LINFER_PAGE;
    uint64_t mid = (gu + align - 1) / align * align;
    uint64_t stride = mid + (dn + align - 1) / align * align;
    uint64_t n = (budget - sizeof(ExpertCache)) / (stride + sizeof(ExpertSlot));
    if (n > b->byte_len / gu) n = b->byte_len / gu;
    if (!n) return 0;
    /* budget and stride are 4 KiB multiples, so rounding metadata up to 4 KiB
       still fits. Account for the final partial OS page even on 16 KiB hosts. */
    uint64_t payload = (sizeof(ExpertCache) + n * sizeof(ExpertSlot) + align - 1) / align * align;
    uint64_t total = (payload + n * stride + page - 1) / page * page;
    if (total > budget) return EOVERFLOW;
    ExpertCache *a = mmap(NULL, (size_t)total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (a == MAP_FAILED) return errno;
    a->stats[0] = n;
    a->stats[6] = total;
    a->gu_bytes = gu; a->dn_bytes = dn;
    a->payload = (size_t)payload; a->stride = (size_t)stride; a->dn_start = (size_t)mid;
    b->cache = a;
    *used = total;
    return 0;
}

LEAN_EXPORT lean_obj_res linfer_bank_cache_set(uint64_t bank_id, uint64_t budget_bytes, uint64_t gu_bytes, uint64_t dn_bytes) {
    LinferBank *b = bank_acquire(bank_id);
    if (!b) return linfer_err("invalid cache bank", EINVAL);
    uint64_t used;
    pthread_mutex_lock(&g_bank_mu);
    int rc = cache_set_locked(b, budget_bytes, gu_bytes, dn_bytes, &used);
    pthread_mutex_unlock(&g_bank_mu);
    bank_release(b);
    if (rc) return linfer_err("bank cache configuration", rc);
    return lean_io_result_mk_ok(lean_box_uint64(used));
}

LEAN_EXPORT lean_obj_res linfer_bank_cache_get(uint64_t bank_id, uint32_t tag) {
    if (tag >= 7) return linfer_err("invalid cache counter", EINVAL);
    LinferBank *b = bank_acquire(bank_id);
    if (!b) return linfer_err("invalid cache bank", EINVAL);
    pthread_mutex_lock(&g_bank_mu);
    uint64_t value = b->cache ? b->cache->stats[tag] : 0;
    pthread_mutex_unlock(&g_bank_mu);
    bank_release(b);
    return lean_io_result_mk_ok(lean_box_uint64(value));
}

/* Called after draining this bank. Remove references in other owners before
   reusing its slot, even if a future generation counter wraps. */
static int cache_close_locked(LinferBank *b) {
    int rc = cache_free_locked(b);
    if (rc) return rc;
    for (unsigned j = 0; j < LINFER_MAX_BANKS; ++j) {
        ExpertCache *a = g_banks[j].cache;
        if (!a) continue;
        for (size_t i = 0; i < a->stats[0]; ++i)
            if (a->slots[i].down == b) a->slots[i].down = NULL;
    }
    return 0;
}


static int odirect_read_span(int fd, uint64_t file_off, uint64_t file_size, uint8_t *dst, uint64_t len) {
    if (file_size > (uint64_t)INT64_MAX - 4095ULL) return EOVERFLOW;
    if (file_off > file_size || len > file_size - file_off) return EIO;
    uint64_t base = file_off & ~4095ULL, end = (file_off + len + 4095ULL) & ~4095ULL;
    uint64_t span = end - base;
    void *bounce = NULL;
    size_t chunk_cap = (span < (4ULL << 20)) ? (size_t)span : (4u << 20);
    int rc = posix_memalign(&bounce, LINFER_PAGE, chunk_cap);
    if (rc != 0) return rc;
    uint64_t cur = base;
    while (cur < file_off + len) {
        size_t ask = (end - cur < chunk_cap) ? (size_t)(end - cur) : chunk_cap;
        size_t got = 0;
        while (got < ask && cur + got < file_size) {
            ssize_t n = pread(fd, (char *)bounce + got, ask - got, (off_t)(cur + got));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { int e = (n < 0) ? errno : EIO; free(bounce); return e; }
            got += (size_t)n;
        }
        uint64_t c0 = (cur < file_off) ? file_off : cur;
        uint64_t c1 = (cur + got > file_off + len) ? (file_off + len) : (cur + got);
        if (c1 <= c0) { free(bounce); return EIO; }
        memcpy(dst + (c0 - file_off), (uint8_t *)bounce + (c0 - cur), (size_t)(c1 - c0));
        cur += ask;
    }
    free(bounce);
    return 0;
}

LEAN_EXPORT lean_obj_res linfer_bank_open(b_lean_obj_arg path, uint64_t file_off, uint64_t byte_len, uint64_t cdsp_h64, uint32_t paged) {
    const char *s = lean_string_cstr(path);
    size_t n = strlen(s);
    if (n == 0 || n + 1 != lean_string_size(path)) return linfer_err("invalid bank path", EINVAL);
    if (file_off % LINFER_PAGE != 0 || byte_len == 0 || byte_len > (64ULL << 30))
        return linfer_err("invalid bank offset or byte_len", EINVAL);
    int fd = open_uncached(s, O_RDONLY);
    if (fd < 0) return linfer_err("uncached open failed", errno);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        int e = errno; close(fd); return linfer_err("bank fstat failed", e ? e : EINVAL);
    }
    uint64_t fsz = (uint64_t)st.st_size;
    if (file_off > fsz || byte_len > fsz - file_off) {
        close(fd); return linfer_err("bank range past EOF", EIO);
    }
    uint8_t *ptr = NULL; int is_rpc = 0;
    if (!paged) {
        uint64_t alen = (byte_len + 4095ULL) & ~4095ULL;
        if (cdsp_h64 != 0 && alen + BR_EXTRA <= BR_LIMIT && cdsp_bind() == 0 && g_rpcmem_alloc && g_rpcmem_free) {
            uint8_t *base = g_rpcmem_alloc(25, 1u, (int)alen + BR_EXTRA);
            if (!base && !bridge_path) base = g_rpcmem_alloc(25, 0u, (int)alen + BR_EXTRA);
            if (base) {
                memset(base, 0, BR_CTRL);
                ptr = base + BR_CTRL;
                is_rpc = 1;
            }
        }
        if (!ptr) {
            int rc = posix_memalign((void **)&ptr, LINFER_PAGE, (size_t)alen);
            if (rc != 0) { close(fd); return linfer_err("bank posix_memalign failed", rc); }
        }
        if (alen > byte_len) memset(ptr + byte_len, 0, (size_t)(alen - byte_len));
        int rrc = odirect_read_span(fd, file_off, fsz, ptr, byte_len);
        close(fd); fd = -1;
        if (rrc != 0) {
            if (is_rpc) g_rpcmem_free(ptr - BR_CTRL); else free(ptr);
            return linfer_err("bank O_DIRECT preload failed", rrc);
        }
        if (is_rpc) {
            if (bridge_path) bridge_map_bank(ptr - BR_CTRL);
            else native_map_bank(cdsp_h64, ptr - BR_CTRL, (uint32_t)(alen + BR_EXTRA));
        }
    }
    pthread_mutex_lock(&g_bank_mu);
    for (uint32_t i = 0; i < LINFER_MAX_BANKS; i++) {
        if (!g_banks[i].in_use) {
            uint32_t g = g_banks[i].gen + 1u; if (g == 0u) g = 1u;
            g_banks[i] = (LinferBank){ 1, 0, paged ? 1 : 0, is_rpc, fd, g, 0u, ptr, file_off, byte_len, fsz, NULL };
            uint64_t hid = ((uint64_t)g << 16) | (i + 1u);
            pthread_mutex_unlock(&g_bank_mu);
            return lean_io_result_mk_ok(lean_box_uint64(hid));
        }
    }
    pthread_mutex_unlock(&g_bank_mu);
    if (fd >= 0) close(fd);
    if (ptr) { if (is_rpc) { native_unmap_bank(ptr - BR_CTRL); g_rpcmem_free(ptr - BR_CTRL); } else free(ptr); }
    return linfer_err("bank table full", ENOMEM);
}

#ifdef LINFER_ENABLE_CUDA
#include "../cuda/dispatch.h"
#endif

LEAN_EXPORT lean_obj_res linfer_bank_close(uint64_t bank_id) {
    if ((bank_id >> 48) != 0u) return linfer_err("invalid bank_id", EINVAL);
    uint32_t slot = (uint32_t)(bank_id & 0xFFFFu), gen = (uint32_t)(bank_id >> 16);
    if (slot == 0u || slot > LINFER_MAX_BANKS) return linfer_err("invalid bank_id", EINVAL);
    pthread_mutex_lock(&g_bank_mu);
    LinferBank *b = &g_banks[slot - 1u];
    if (!b->in_use || b->closing || b->gen != gen) {
        pthread_mutex_unlock(&g_bank_mu); return linfer_err("stale or closed bank_id", EINVAL);
    }
    b->closing = 1;
    while (b->active_ops > 0u) pthread_cond_wait(&g_bank_cv, &g_bank_mu);
    int rc = cache_close_locked(b);
    if (rc) {
        b->closing = 0;
        pthread_mutex_unlock(&g_bank_mu);
        return linfer_err("bank cache cleanup", rc);
    }
#ifdef LINFER_ENABLE_CUDA
    rc = cuda_drop_bank(bank_id, b);
    if (rc) {
        b->closing = 0;
        pthread_mutex_unlock(&g_bank_mu);
        return linfer_err("CUDA bank cleanup", rc);
    }
#endif
    uint8_t *ptr = b->ptr; int is_rpc = b->is_rpcmem, fd = b->fd;
    b->ptr = NULL; b->fd = -1; b->in_use = 0; b->closing = 0; b->gen++;
    pthread_mutex_unlock(&g_bank_mu);
    linfer_vk_unregister_bank(slot - 1u);
    if (fd >= 0) close(fd);
    if (ptr) { if (is_rpc && g_rpcmem_free) { native_unmap_bank(ptr - BR_CTRL); g_rpcmem_free(ptr - BR_CTRL); } else free(ptr); }
    return lean_io_result_mk_ok(lean_box(0));
}

static inline float host_bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } c = { (uint32_t)b << 16 }; return c.f;
}
static inline float host_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, em = h & 0x7FFFu;
    union { uint32_t u; float f; } c;
    if (em >= 0x0400u && em < 0x7C00u) c.u = sign | ((em + 0x1C000u) << 13);
    else if (em == 0u) c.u = sign;
    else if (em >= 0x7C00u) c.u = sign | 0x7F800000u | ((em & 0x3FFu) << 13);
    else { uint32_t e = 113u, m = em; while ((m & 0x400u) == 0) { m <<= 1; e--; } c.u = sign | (e << 23) | ((m & 0x3FFu) << 13); }
    return c.f;
}
static void host_fwht64(float *x) {
    for (uint32_t len = 1; len < 64u; len <<= 1)
        for (uint32_t i = 0; i < 64u; i += (len << 1))
            for (uint32_t j = 0; j < len; j++) {
                float a = x[i + j], b = x[i + j + len]; x[i + j] = a + b; x[i + j + len] = a - b;
            }
    for (uint32_t i = 0; i < 64u; i++) x[i] *= 0.125f;
}
static void host_fwht_n(float *x, uint32_t n) {
    if (n == 64u) { host_fwht64(x); return; }
    for (uint32_t len = 1; len < n; len <<= 1)
        for (uint32_t i = 0; i < n; i += (len << 1))
            for (uint32_t j = 0; j < len; j++) {
                float a = x[i + j], b = x[i + j + len]; x[i + j] = a + b; x[i + j + len] = a - b;
            }
    float sc = 1.f / sqrtf((float)n);
    for (uint32_t i = 0; i < n; i++) x[i] *= sc;
}
static inline float host_e2m1_to_f32(uint32_t c) {
    static const float lut[8] = { 0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f };
    float v = lut[c & 7u];
    return (c & 8u) ? -v : v;
}
static inline float host_e4m3_to_f32(uint8_t b, int *ok) {
    uint32_t em = b & 0x7Fu;
    if (em == 0x7Fu) { if (ok) *ok = 0; return 0.f; }
    uint32_t e = em >> 3, m = em & 7u;
    float v = e ? ldexpf(1.f + (float)m * 0.125f, (int)e - 7) : ldexpf((float)m, -9);
    return (b & 0x80u) ? -v : v;
}
static int validate_nvfp4_tiles(const uint8_t *w_ptr, uint32_t row_tiles, uint32_t col_tiles) {
    size_t n_st = (size_t)row_tiles * col_tiles;
    for (size_t t = 0; t < n_st; ++t) {
        const uint8_t *st = w_ptr + t * 2432u;
        for (uint32_t i = 0; i < 256u; ++i)
            if ((st[2048u + i] & 0x7Fu) == 0x7Fu) return EINVAL;
        for (uint32_t g = 0; g < 16u; ++g) {
            uint32_t u;
            memcpy(&u, st + 2304u + g * 4u, 4u);
            if ((u & 0x7F800000u) == 0x7F800000u) return EINVAL;
        }
    }
    return 0;
}

LEAN_EXPORT lean_obj_res linfer_bank_read_f32(uint64_t bank_id, uint64_t in_bank_off, uint32_t count, uint32_t dtype_tag) {
    if (count == 0u || count > (64u << 20)) return linfer_err("invalid read count", EINVAL);
    uint64_t eb = (dtype_tag == 0u) ? 1u : (dtype_tag == 5u) ? 2u : (dtype_tag == 6u) ? 4u : 0u;
    if (eb == 0u) return linfer_err("unsupported dtype_tag", EINVAL);
    uint64_t raw_len = (uint64_t)count * eb, out_len = (dtype_tag == 0u) ? raw_len : ((uint64_t)count * 4u);
    LinferBank *b = bank_acquire(bank_id);
    if (!b) return linfer_err("invalid bank_id", EINVAL);
    if (in_bank_off > b->byte_len || raw_len > b->byte_len - in_bank_off) {
        bank_release(b); return linfer_err("bank read out of bounds", EINVAL);
    }
    uint8_t *tmp = NULL; const uint8_t *src = NULL;
    if (b->paged) {
        tmp = (uint8_t *)malloc((size_t)raw_len);
        if (!tmp) { bank_release(b); return linfer_err("malloc failed", ENOMEM); }
        int rrc = odirect_read_span(b->fd, b->file_off + in_bank_off, b->file_size, tmp, raw_len);
        if (rrc != 0) { free(tmp); bank_release(b); return linfer_err("paged pread failed", rrc); }
        src = tmp;
    } else src = b->ptr + in_bank_off;
    lean_object *ba = lean_alloc_sarray(1, (size_t)out_len, (size_t)out_len);
    if (dtype_tag == 0u || dtype_tag == 6u) {
        memcpy(lean_sarray_cptr(ba), src, (size_t)out_len);
    } else {
        float *dst = (float *)lean_sarray_cptr(ba);
        for (uint32_t i = 0; i < count; i++) {
            uint16_t u = (uint16_t)src[2u * i] | ((uint16_t)src[2u * i + 1u] << 8);
            dst[i] = host_bf16_to_f32(u);
        }
    }
    if (tmp) free(tmp);
    bank_release(b);
    return lean_io_result_mk_ok(ba);
}

static uint64_t g_byte_expand[256];
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static int g_use_avx2 = 0;
#endif
static pthread_once_t g_gemm_once = PTHREAD_ONCE_INIT;

static void gemm_init_once(void) {
    (void)linfer_backend_register(&g_linfer_backend_cpu);
    (void)linfer_backend_register(&g_linfer_backend_cdsp);
    (void)linfer_backend_register(&g_linfer_backend_cuda);
    (void)linfer_backend_register(&g_linfer_backend_amx);
    (void)linfer_backend_register(&g_linfer_backend_ane);
    (void)linfer_backend_register(&g_linfer_backend_gpu);
    for (uint32_t b = 0; b < 256u; b++) {
        uint64_t v = 0;
        for (uint32_t j = 0; j < 8u; j++) v |= (uint64_t)((b >> j) & 1u) << (8u * j);
        g_byte_expand[b] = v;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2")) g_use_avx2 = 1;
#elif defined(LINFER_ARM_DOT)
#if defined(__linux__) && defined(HWCAP_ASIMDDP)
    g_use_dot = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
    g_use_dot = 1; /* compiler target requires dotprod */
#endif
#endif
}

static inline void unpack_group64(const uint8_t *gp, uint32_t cdsp_fmt, uint32_t bits, uint8_t *u64) {
    if (cdsp_fmt == 1u) {
        for (uint32_t i = 0; i < 32u; i++) {
            uint8_t v = gp[i];
            u64[2u * i] = v & 0x0Fu;
            u64[2u * i + 1u] = v >> 4;
        }
    } else {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        for (uint32_t by = 0; by < 8u; by++) {
            uint64_t acc8 = 0;
            for (uint32_t p = 0; p < bits; p++) acc8 |= g_byte_expand[gp[8u * p + by]] << p;
            memcpy(u64 + 8u * by, &acc8, 8u);
        }
#else
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t by = k >> 3, bi = k & 7u, u = 0u;
            for (uint32_t p = 0; p < bits; p++) u |= (((uint32_t)gp[8u * p + by] >> bi) & 1u) << p;
            u64[k] = (uint8_t)u;
        }
#endif
    }
}

LEAN_EXPORT lean_obj_res linfer_bank_embed_row(uint64_t bank_id, uint64_t in_bank_off, uint32_t fmt_tag, uint32_t rows, uint32_t cols, uint32_t had_block, uint32_t row_idx) {
    if (!rows || rows > (1u << 24) || !cols || cols > 65536u || row_idx >= rows)
        return linfer_err("invalid embed_row args", EINVAL);
    if (fmt_tag == 5u || fmt_tag == 6u) {
        uint64_t eb = (fmt_tag == 5u) ? 2u : 4u, delta = (uint64_t)row_idx * cols * eb;
        if (delta > UINT64_MAX - in_bank_off) return linfer_err("embed_row offset overflow", EOVERFLOW);
        return linfer_bank_read_f32(bank_id, in_bank_off + delta, cols, fmt_tag);
    }
    if (fmt_tag > 3u && fmt_tag != 7u) return linfer_err("unsupported embed fmt_tag", EINVAL);
    pthread_once(&g_gemm_once, gemm_init_once);
    uint32_t cdsp_fmt = (fmt_tag <= 3u) ? (3u - fmt_tag) : 0u;
    uint32_t bits = (fmt_tag == 7u) ? 4u : ((cdsp_fmt == 0u) ? 8u : (cdsp_fmt == 1u) ? 4u : (cdsp_fmt == 2u) ? 3u : 2u);
    float offset = (cdsp_fmt == 0u) ? -128.f : (cdsp_fmt == 1u) ? -8.f : (cdsp_fmt == 2u) ? -4.f : -1.5f;
    uint32_t gb = 8u * bits, pb = 64u * gb, total_st = (fmt_tag == 7u) ? 2432u : (pb + 128u);
    uint32_t pad_rows = (rows + 63u) & ~63u, pad_cols = (cols + 63u) & ~63u;
    uint32_t col_tiles = pad_cols >> 6, rt = row_idx >> 6, lr = row_idx & 63u;
    uint64_t need_w = (uint64_t)(pad_rows >> 6) * col_tiles * total_st;
    uint64_t rt_off = in_bank_off + (uint64_t)rt * col_tiles * total_st, rt_len = (uint64_t)col_tiles * total_st;
    LinferBank *b = bank_acquire(bank_id);
    if (!b) return linfer_err("invalid bank_id", EINVAL);
    if (in_bank_off > b->byte_len || need_w > b->byte_len - in_bank_off) {
        bank_release(b); return linfer_err("embed_row out of bounds", EINVAL);
    }
    uint8_t *tmp = NULL; const uint8_t *rt_ptr = NULL;
    if (b->paged) {
        tmp = (uint8_t *)malloc((size_t)rt_len);
        if (!tmp) { bank_release(b); return linfer_err("malloc failed", ENOMEM); }
        int rrc = odirect_read_span(b->fd, b->file_off + rt_off, b->file_size, tmp, rt_len);
        if (rrc != 0) { free(tmp); bank_release(b); return linfer_err("paged embed pread failed", rrc); }
        rt_ptr = tmp;
    } else rt_ptr = b->ptr + rt_off;
    if (fmt_tag == 7u && validate_nvfp4_tiles(rt_ptr, 1u, col_tiles) != 0) {
        if (tmp) free(tmp);
        bank_release(b);
        return linfer_err("nvfp4Tile NaN/non-finite scale rejected", EINVAL);
    }
    float *row_pad = (float *)calloc(pad_cols, sizeof(float));
    if (!row_pad) { if (tmp) free(tmp); bank_release(b); return linfer_err("calloc failed", ENOMEM); }
    uint8_t u64[64];
    if (fmt_tag == 7u) {
        for (uint32_t cg = 0; cg < col_tiles; cg++) {
            const uint8_t *st = rt_ptr + (size_t)cg * 2432u, *gp = st + lr * 32u, *ms = st + 2048u + lr * 4u;
            float s2, *dst = row_pad + (cg << 6);
            memcpy(&s2, st + 2304u + (lr >> 2) * 4u, 4u);
            for (uint32_t blk = 0; blk < 4u; blk++) {
                float eff = s2 * host_e4m3_to_f32(ms[blk], NULL);
                for (uint32_t k = 0; k < 8u; k++) {
                    uint8_t nb = gp[blk * 8u + k];
                    dst[blk * 16u + 2u * k]      = eff * host_e2m1_to_f32(nb & 15u);
                    dst[blk * 16u + 2u * k + 1u] = eff * host_e2m1_to_f32(nb >> 4);
                }
            }
        }
        if (had_block >= 64u && (had_block & (had_block - 1u)) == 0u && (cols % had_block) == 0u)
            for (uint32_t off = 0; off < cols; off += had_block) host_fwht_n(row_pad + off, had_block);
    } else {
        for (uint32_t cg = 0; cg < col_tiles; cg++) {
            const uint8_t *st = rt_ptr + (size_t)cg * total_st, *gp = st + lr * gb;
            uint16_t sb = (uint16_t)st[pb + lr * 2u] | ((uint16_t)st[pb + lr * 2u + 1u] << 8);
            float sc = host_fp16_to_f32(sb), *dst = row_pad + (cg << 6);
            unpack_group64(gp, cdsp_fmt, bits, u64);
            for (uint32_t k = 0; k < 64u; k++) dst[k] = sc * ((float)u64[k] + offset);
            if (had_block == 64u && fmt_tag <= 2u) host_fwht64(dst);
        }
    }
    if (tmp) free(tmp);
    bank_release(b);
    lean_object *ba = lean_alloc_sarray(1, (size_t)cols * 4u, (size_t)cols * 4u);
    memcpy(lean_sarray_cptr(ba), row_pad, (size_t)cols * 4u);
    free(row_pad);
    return lean_io_result_mk_ok(ba);
}

typedef struct {
    uint32_t fmt_tag, cdsp_fmt, bits, gb, pb, total_st, m_tok, rows, cols, col_tiles;
    const uint8_t *w_ptr;
    const float *x_raw, *xs_all, *bias_all;
    const int8_t *xq_all;
    float *y_out;
} HostGemmCtx;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static inline int32_t hsum256_epi32_avx2(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2")))
static void host_gemm_quant_range_avx2(const HostGemmCtx *c, uint32_t r0, uint32_t r1) {
    uint32_t ct = c->col_tiles, tst = c->total_st, gb = c->gb, pb = c->pb, bits = c->bits;
    const __m256i ones = _mm256_set1_epi16(1), m7 = _mm256_set1_epi8(0x7F), m6 = _mm256_set1_epi8(0x40);
    uint8_t u64[64] __attribute__((aligned(32)));
    for (uint32_t r = r0; r < r1; r++) {
        uint32_t rt = r >> 6, lr = r & 63u;
        float acc[16];
        for (uint32_t m0 = 0; m0 < c->m_tok; m0 += 16u) {
            uint32_t mb = (c->m_tok - m0 < 16u) ? (c->m_tok - m0) : 16u;
            for (uint32_t m = 0; m < mb; m++) acc[m] = 0.f;
            for (uint32_t cg = 0; cg < ct; cg++) {
                const uint8_t *st = c->w_ptr + (size_t)(rt * ct + cg) * tst, *gp = st + lr * gb;
                uint16_t sb = (uint16_t)st[pb + lr * 2u] | ((uint16_t)st[pb + lr * 2u + 1u] << 8);
                float sc = host_fp16_to_f32(sb);
                unpack_group64(gp, c->cdsp_fmt, bits, u64);
                __m256i u0 = _mm256_load_si256((const __m256i *)u64);
                __m256i u1 = _mm256_load_si256((const __m256i *)(u64 + 32));
                if (bits <= 4u) {
                    for (uint32_t m = 0; m < mb; m++) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        const int8_t *xq = c->xq_all + idx * 64u;
                        __m256i x0 = _mm256_loadu_si256((const __m256i *)xq);
                        __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + 32));
                        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x0), ones);
                        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x1), ones);
                        int32_t dot = hsum256_epi32_avx2(_mm256_add_epi32(p0, p1));
                        acc[m] += sc * ((float)dot * c->xs_all[idx] + c->bias_all[idx]);
                    }
                } else {
                    __m256i lo0 = _mm256_and_si256(u0, m7), lo1 = _mm256_and_si256(u1, m7);
                    __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(u0, 1), m6);
                    __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(u1, 1), m6);
                    for (uint32_t m = 0; m < mb; m++) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        const int8_t *xq = c->xq_all + idx * 64u;
                        __m256i x0 = _mm256_loadu_si256((const __m256i *)xq);
                        __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + 32));
                        __m256i sl = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(lo0, x0), ones),
                                                      _mm256_madd_epi16(_mm256_maddubs_epi16(lo1, x1), ones));
                        __m256i sh = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(hi0, x0), ones),
                                                      _mm256_madd_epi16(_mm256_maddubs_epi16(hi1, x1), ones));
                        int32_t dot = hsum256_epi32_avx2(_mm256_add_epi32(sl, _mm256_slli_epi32(sh, 1)));
                        acc[m] += sc * ((float)dot * c->xs_all[idx] + c->bias_all[idx]);
                    }
                }
            }
            for (uint32_t m = 0; m < mb; m++) c->y_out[(size_t)(m0 + m) * c->rows + r] = acc[m];
        }
    }
}
#endif

#if defined(__aarch64__)
static inline int32_t dot64_u7_i8_neon(const uint8_t *u, const int8_t *x) {
    int8x16_t u0 = vreinterpretq_s8_u8(vld1q_u8(u)), u1 = vreinterpretq_s8_u8(vld1q_u8(u + 16));
    int8x16_t u2 = vreinterpretq_s8_u8(vld1q_u8(u + 32)), u3 = vreinterpretq_s8_u8(vld1q_u8(u + 48));
    int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
    int16x8_t p01 = vmlal_s8(vmull_s8(vget_low_s8(u0), vget_low_s8(x0)), vget_high_s8(u0), vget_high_s8(x0));
    int16x8_t p23 = vmlal_s8(vmull_s8(vget_low_s8(u1), vget_low_s8(x1)), vget_high_s8(u1), vget_high_s8(x1));
    int16x8_t p45 = vmlal_s8(vmull_s8(vget_low_s8(u2), vget_low_s8(x2)), vget_high_s8(u2), vget_high_s8(x2));
    int16x8_t p67 = vmlal_s8(vmull_s8(vget_low_s8(u3), vget_low_s8(x3)), vget_high_s8(u3), vget_high_s8(x3));
    int32x4_t acc = vpaddlq_s16(p01);
    acc = vpadalq_s16(acc, p23);
    acc = vpadalq_s16(acc, p45);
    acc = vpadalq_s16(acc, p67);
    return vaddvq_s32(acc);
}
#endif

#if defined(LINFER_ARM_DOT)
/* The order of the 64 products in an integer dot product is free, so the cheapest unpack order is
   used and the activations are permuted once per tile to match.
   Bit-planes: weight 8*i+j goes to byte 8*j+i (8x8 transpose). HQ4: low nibbles, then high ones. */
static inline __attribute__((always_inline)) void hq_permute_x(const int8_t *x, uint32_t bits, int8x16_t o[4]) {
    int8x16_t a = vld1q_s8(x), b = vld1q_s8(x + 16), c = vld1q_s8(x + 32), d = vld1q_s8(x + 48);
    int8x16_t e0 = vuzp1q_s8(a, b), e1 = vuzp1q_s8(c, d), o0 = vuzp2q_s8(a, b), o1 = vuzp2q_s8(c, d);
    if (bits == 4u) { o[0] = e0; o[1] = o0; o[2] = e1; o[3] = o1; return; }
    /* e: columns 0 2 4 6 of rows 0-3 | 4-7; o: columns 1 3 5 7. */
    int8x16_t e04 = vuzp1q_s8(e0, e1), e26 = vuzp2q_s8(e0, e1);
    int8x16_t o15 = vuzp1q_s8(o0, o1), o37 = vuzp2q_s8(o0, o1);
    int8x16_t c04 = vuzp1q_s8(e04, e04), c15 = vuzp1q_s8(o15, o15), c26 = vuzp1q_s8(e26, e26), c37 = vuzp1q_s8(o37, o37);
    int8x16_t d04 = vuzp2q_s8(e04, e04), d15 = vuzp2q_s8(o15, o15), d26 = vuzp2q_s8(e26, e26), d37 = vuzp2q_s8(o37, o37);
#define LINFER_LO64(p, q) vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(p), vreinterpretq_s64_s8(q)))
    o[0] = LINFER_LO64(c04, c15); o[1] = LINFER_LO64(c26, c37);
    o[2] = LINFER_LO64(d04, d15); o[3] = LINFER_LO64(d26, d37);
#undef LINFER_LO64
}

static inline __attribute__((always_inline)) void hq_unpack(const uint8_t *gp, uint32_t bits, int8x16_t w[4]) {
    if (bits == 4u) {
        uint8x16_t m15 = vdupq_n_u8(15), v0 = vld1q_u8(gp), v1 = vld1q_u8(gp + 16);
        w[0] = vreinterpretq_s8_u8(vandq_u8(v0, m15)); w[1] = vreinterpretq_s8_u8(vshrq_n_u8(v0, 4));
        w[2] = vreinterpretq_s8_u8(vandq_u8(v1, m15)); w[3] = vreinterpretq_s8_u8(vshrq_n_u8(v1, 4));
        return;
    }
    /* Plane pairs (0,1) (2,3) ...: 2-bit fields of bits 0 2 4 6 in the low half, 1 3 5 7 in the high. */
    int8x16_t down = vcombine_s8(vdup_n_s8(0), vdup_n_s8(-1)), up = vcombine_s8(vdup_n_s8(1), vdup_n_s8(0));
    uint8x16_t v[4], m3 = vdupq_n_u8(3);
    for (uint32_t p = 0; p < bits; p += 2u) {
        uint8x8_t a = vld1_u8(gp + 8u * p), b = p + 1u < bits ? vld1_u8(gp + 8u * p + 8u) : vdup_n_u8(0);
        v[p / 2u] = vbslq_u8(vdupq_n_u8(0x55), vshlq_u8(vcombine_u8(a, a), down), vshlq_u8(vcombine_u8(b, b), up));
    }
    if (bits == 2u) {
        w[0] = vreinterpretq_s8_u8(vandq_u8(v[0], m3));
        w[1] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v[0], 2), m3));
        w[2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v[0], 4), m3));
        w[3] = vreinterpretq_s8_u8(vshrq_n_u8(v[0], 6));
        return;
    }
    /* 4-bit fields: weights 0 and 2 of each byte in lo, 1 and 3 in hi. */
    uint8x16_t m33 = vdupq_n_u8(0x33), m15 = vdupq_n_u8(15);
    uint8x16_t lo = vbslq_u8(m33, v[0], vshlq_n_u8(v[1], 2)), hi = vbslq_u8(m33, vshrq_n_u8(v[0], 2), v[1]);
    if (bits == 3u) {
        w[0] = vreinterpretq_s8_u8(vandq_u8(lo, m15)); w[1] = vreinterpretq_s8_u8(vandq_u8(hi, m15));
        w[2] = vreinterpretq_s8_u8(vshrq_n_u8(lo, 4)); w[3] = vreinterpretq_s8_u8(vshrq_n_u8(hi, 4));
        return;
    }
    /* HQ8 levels minus 128, so that they fit SDOT; the kernel adds 128 * sum(x) back. */
    uint8x16_t lo2 = vbslq_u8(m33, v[2], vshlq_n_u8(v[3], 2)), hi2 = vbslq_u8(m33, vshrq_n_u8(v[2], 2), v[3]);
    uint8x16_t s = vdupq_n_u8(128);
    w[0] = vreinterpretq_s8_u8(veorq_u8(s, vbslq_u8(m15, lo, vshlq_n_u8(lo2, 4))));
    w[1] = vreinterpretq_s8_u8(veorq_u8(s, vbslq_u8(m15, hi, vshlq_n_u8(hi2, 4))));
    w[2] = vreinterpretq_s8_u8(veorq_u8(s, vbslq_u8(m15, vshrq_n_u8(lo, 4), lo2)));
    w[3] = vreinterpretq_s8_u8(veorq_u8(s, vbslq_u8(m15, vshrq_n_u8(hi, 4), hi2)));
}

/* Rows r0..r1 of any tile width. Tiles hold 64 padded rows, so groups of 4 rows are always readable;
   rows outside r0..r1 are computed and dropped. Each accumulator adds its tiles in column order. */
#if !defined(__ARM_FEATURE_DOTPROD)
#if defined(__clang__)
__attribute__((target("dotprod")))
#else
__attribute__((target("+dotprod")))
#endif
#endif
static inline __attribute__((always_inline)) void gemm_dot_bits(const HostGemmCtx *c, uint32_t r0, uint32_t r1, const uint32_t bits) {
    uint32_t ct = c->col_tiles, gb = c->gb, nr;
    for (uint32_t r = r0 & ~3u; r < r1; r += nr) {
        uint32_t lr = r & 63u;
        nr = r1 - r < 64u - lr ? (r1 - r + 3u) & ~3u : 64u - lr;
        for (uint32_t m0 = 0; m0 < c->m_tok; m0 += 16u) {
            uint32_t mb = c->m_tok - m0 < 16u ? c->m_tok - m0 : 16u;
            float32x4_t acc[16][16];
            int8x16_t xp[16][4];
            int32x4_t sx[16];
            for (uint32_t i = 0; i < nr / 4u; ++i)
                for (uint32_t m = 0; m < mb; ++m) acc[i][m] = vdupq_n_f32(0.f);
            for (uint32_t cg = 0; cg < ct; ++cg) {
                const uint8_t *st = c->w_ptr + ((size_t)(r >> 6) * ct + cg) * c->total_st;
                const float *xs = c->xs_all + (size_t)m0 * ct + cg, *bs = c->bias_all + (size_t)m0 * ct + cg;
                for (uint32_t m = 0; m < mb; ++m) {
                    hq_permute_x(c->xq_all + ((size_t)(m0 + m) * ct + cg) * 64u, bits, xp[m]);
                    int32_t t = 0;
                    if (bits == 8u) for (int j = 0; j < 4; ++j) t += vaddlvq_s8(xp[m][j]);
                    sx[m] = vdupq_n_s32(128 * t);
                }
                for (uint32_t i = 0; i < nr; i += 4u) {
                    const uint8_t *gp = st + (size_t)(lr + i) * gb;
                    float32x4_t sc = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(st + c->pb + 2u * (lr + i))));
                    int8x16_t w0[4], w1[4], w2[4], w3[4];
                    hq_unpack(gp, bits, w0);
                    hq_unpack(gp + gb, bits, w1);
                    hq_unpack(gp + 2u * gb, bits, w2);
                    hq_unpack(gp + 3u * gb, bits, w3);
                    for (uint32_t m = 0; m < mb; ++m) {
                        int32x4_t d0 = vdupq_n_s32(0), d1 = d0, d2 = d0, d3 = d0;
                        for (int j = 0; j < 4; ++j) {
                            d0 = vdotq_s32(d0, w0[j], xp[m][j]);
                            d1 = vdotq_s32(d1, w1[j], xp[m][j]);
                            d2 = vdotq_s32(d2, w2[j], xp[m][j]);
                            d3 = vdotq_s32(d3, w3[j], xp[m][j]);
                        }
                        float32x4_t d = vcvtq_f32_s32(vaddq_s32(sx[m], vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3))));
                        acc[i / 4u][m] = vfmaq_f32(acc[i / 4u][m], sc,
                                                   vfmaq_n_f32(vdupq_n_f32(bs[(size_t)m * ct]), d, xs[(size_t)m * ct]));
                    }
                }
            }
            for (uint32_t m = 0; m < mb; ++m)
                for (uint32_t i = 0; i < nr; i += 4u) {
                    float *y = c->y_out + (size_t)(m0 + m) * c->rows, v[4];
                    uint32_t row = r + i;
                    if (row >= r0 && row + 4u <= r1) { vst1q_f32(y + row, acc[i / 4u][m]); continue; }
                    vst1q_f32(v, acc[i / 4u][m]);
                    for (uint32_t k = 0; k < 4u; ++k) if (row + k >= r0 && row + k < r1) y[row + k] = v[k];
                }
        }
    }
}

#if !defined(__ARM_FEATURE_DOTPROD)
#if defined(__clang__)
__attribute__((target("dotprod")))
#else
__attribute__((target("+dotprod")))
#endif
#endif
static void host_gemm_dot(const HostGemmCtx *c, uint32_t r0, uint32_t r1) {
    switch (c->bits) {
    case 2u: gemm_dot_bits(c, r0, r1, 2u); break;
    case 3u: gemm_dot_bits(c, r0, r1, 3u); break;
    case 4u: gemm_dot_bits(c, r0, r1, 4u); break;
    default: gemm_dot_bits(c, r0, r1, 8u); break;
    }
}
#endif

static void host_gemm_range(const HostGemmCtx *c, uint32_t r0, uint32_t r1) {
    if (r0 >= r1) return;
    if (c->fmt_tag == 5u || c->fmt_tag == 6u) {
        for (uint32_t r = r0; r < r1; r++) {
            for (uint32_t m = 0; m < c->m_tok; m++) {
                const float *xm = c->x_raw + (size_t)m * c->cols;
                float acc = 0.f;
                if (c->fmt_tag == 5u) {
                    const uint8_t *wb = c->w_ptr + (size_t)r * c->cols * 2u;
                    for (uint32_t k = 0; k < c->cols; k++) {
                        uint16_t u = (uint16_t)wb[2u * k] | ((uint16_t)wb[2u * k + 1u] << 8);
                        acc += host_bf16_to_f32(u) * xm[k];
                    }
                } else {
                    const uint8_t *wb = c->w_ptr + (size_t)r * c->cols * 4u;
                    for (uint32_t k = 0; k < c->cols; k++) {
                        float wf; memcpy(&wf, wb + 4u * k, 4u);
                        acc += wf * xm[k];
                    }
                }
                c->y_out[(size_t)m * c->rows + r] = acc;
            }
        }
        return;
    }
    if (c->fmt_tag == 7u) {
        uint32_t ct = c->col_tiles;
        for (uint32_t r = r0; r < r1; r++) {
            uint32_t rt = r >> 6, lr = r & 63u;
            for (uint32_t m = 0; m < c->m_tok; m++) {
                float acc = 0.f;
                const float *xm = c->x_raw ? (c->x_raw + (size_t)m * c->cols) : NULL;
                for (uint32_t cg = 0; cg < ct; cg++) {
                    const uint8_t *st = c->w_ptr + (size_t)(rt * ct + cg) * 2432u;
                    const uint8_t *gp = st + lr * 32u, *ms = st + 2048u + lr * 4u;
                    float s2, tile_acc = 0.f;
                    memcpy(&s2, st + 2304u + (lr >> 2) * 4u, 4u);
                    if (xm) {
                        uint32_t base_c = cg << 6;
                        for (uint32_t blk = 0; blk < 4u; blk++) {
                            float blk_acc = 0.f, msf = host_e4m3_to_f32(ms[blk], NULL);
                            uint32_t bc = base_c + (blk << 4);
                            for (uint32_t k = 0; k < 8u; k++) {
                                uint8_t nb = gp[blk * 8u + k];
                                uint32_t c0 = bc + 2u * k;
                                float x0 = (c0 < c->cols) ? xm[c0] : 0.f;
                                float x1 = (c0 + 1u < c->cols) ? xm[c0 + 1u] : 0.f;
                                blk_acc += host_e2m1_to_f32(nb & 15u) * x0 + host_e2m1_to_f32(nb >> 4) * x1;
                            }
                            tile_acc += msf * blk_acc;
                        }
                        acc += s2 * tile_acc;
                    } else {
                        size_t idx = (size_t)m * ct + cg;
                        const int8_t *xq = c->xq_all + idx * 64u;
                        for (uint32_t blk = 0; blk < 4u; blk++) {
                            float blk_acc = 0.f, msf = host_e4m3_to_f32(ms[blk], NULL);
                            for (uint32_t k = 0; k < 8u; k++) {
                                uint8_t nb = gp[blk * 8u + k];
                                blk_acc += host_e2m1_to_f32(nb & 15u) * (float)xq[blk * 16u + 2u * k] +
                                           host_e2m1_to_f32(nb >> 4)  * (float)xq[blk * 16u + 2u * k + 1u];
                            }
                            tile_acc += msf * blk_acc;
                        }
                        acc += s2 * tile_acc * c->xs_all[idx];
                    }
                }
                c->y_out[(size_t)m * c->rows + r] = acc;
            }
        }
        return;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (g_use_avx2) { host_gemm_quant_range_avx2(c, r0, r1); return; }
#elif defined(LINFER_ARM_DOT)
    if (g_use_dot) { host_gemm_dot(c, r0, r1); return; }
#endif
    uint32_t ct = c->col_tiles, tst = c->total_st, gb = c->gb, pb = c->pb, bits = c->bits;
    uint8_t u64[64] __attribute__((aligned(16)));
    for (uint32_t r = r0; r < r1; r++) {
        uint32_t rt = r >> 6, lr = r & 63u;
        float acc[16];
        for (uint32_t m0 = 0; m0 < c->m_tok; m0 += 16u) {
            uint32_t mb = (c->m_tok - m0 < 16u) ? (c->m_tok - m0) : 16u;
            for (uint32_t m = 0; m < mb; m++) acc[m] = 0.f;
            for (uint32_t cg = 0; cg < ct; cg++) {
                const uint8_t *st = c->w_ptr + (size_t)(rt * ct + cg) * tst, *gp = st + lr * gb;
                uint16_t sb = (uint16_t)st[pb + lr * 2u] | ((uint16_t)st[pb + lr * 2u + 1u] << 8);
                float sc = host_fp16_to_f32(sb);
                unpack_group64(gp, c->cdsp_fmt, bits, u64);
#if defined(__aarch64__)
                if (bits <= 4u) {
                    for (uint32_t m = 0; m < mb; m++) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        int32_t dot = dot64_u7_i8_neon(u64, c->xq_all + idx * 64u);
                        acc[m] = fmaf(sc, fmaf((float)dot, c->xs_all[idx], c->bias_all[idx]), acc[m]);
                    }
                } else {
                    uint8_t lo[64], hi[64];
                    uint8x16_t m7 = vdupq_n_u8(0x7Fu), m6 = vdupq_n_u8(0x40u);
                    for (uint32_t o = 0; o < 64u; o += 16u) {
                        uint8x16_t uv = vld1q_u8(u64 + o);
                        vst1q_u8(lo + o, vandq_u8(uv, m7));
                        vst1q_u8(hi + o, vandq_u8(vshrq_n_u8(uv, 1), m6));
                    }
                    for (uint32_t m = 0; m < mb; m++) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        const int8_t *xq = c->xq_all + idx * 64u;
                        int32_t dot = dot64_u7_i8_neon(lo, xq) + 2 * dot64_u7_i8_neon(hi, xq);
                        acc[m] = fmaf(sc, fmaf((float)dot, c->xs_all[idx], c->bias_all[idx]), acc[m]);
                    }
                }
#else
                for (uint32_t m = 0; m < mb; m++) {
                    size_t idx = (size_t)(m0 + m) * ct + cg;
                    const int8_t *xq = c->xq_all + idx * 64u;
                    int32_t dot = 0;
                    for (uint32_t k = 0; k < 64u; k++) dot += (int32_t)u64[k] * (int32_t)xq[k];
                    acc[m] += sc * ((float)dot * c->xs_all[idx] + c->bias_all[idx]);
                }
#endif
            }
            for (uint32_t m = 0; m < mb; m++) c->y_out[(size_t)(m0 + m) * c->rows + r] = acc[m];
        }
    }
}

static void host_gemm_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const HostGemmCtx *c = (const HostGemmCtx *)vctx;
    uint32_t per = (c->rows + nth - 1u) / nth;
    uint32_t r0 = tid * per, r1 = (r0 + per < c->rows) ? (r0 + per) : c->rows;
    host_gemm_range(c, r0, r1);
}

typedef struct {
    HostGemmCtx base;
    uint32_t by_tokens, step, next_pos;
} GemmStealCtx;

static void host_gemm_steal_par(const void *vctx, uint32_t tid, uint32_t nth) {
    (void)tid; (void)nth;
    GemmStealCtx *s = (GemmStealCtx *)vctx;
    const HostGemmCtx *c = &s->base;
    if (s->by_tokens) {
        for (;;) {
            uint32_t m0 = __atomic_fetch_add(&s->next_pos, s->step, __ATOMIC_RELAXED);
            if (m0 >= c->m_tok) break;
            uint32_t mb = (m0 + s->step < c->m_tok) ? s->step : (c->m_tok - m0);
            HostGemmCtx sub = *c;
            sub.m_tok = mb;
            if (c->x_raw) sub.x_raw = c->x_raw + (size_t)m0 * c->cols;
            if (c->xq_all) sub.xq_all = c->xq_all + (size_t)m0 * c->col_tiles * 64u;
            if (c->xs_all) sub.xs_all = c->xs_all + (size_t)m0 * c->col_tiles;
            if (c->bias_all) sub.bias_all = c->bias_all + (size_t)m0 * c->col_tiles;
            sub.y_out = c->y_out + (size_t)m0 * c->rows;
            host_gemm_range(&sub, 0u, c->rows);
        }
    } else {
        for (;;) {
            uint32_t r0 = __atomic_fetch_add(&s->next_pos, s->step, __ATOMIC_RELAXED);
            if (r0 >= c->rows) break;
            uint32_t r1 = (r0 + s->step < c->rows) ? (r0 + s->step) : c->rows;
            host_gemm_range(c, r0, r1);
        }
    }
}

static void quant_act_tiles(const float *x_in, uint32_t m_tok, uint32_t cols, uint32_t do_fwht, float offset, int8_t *xq_all, float *xs_all, float *bias_all, float *x_work) {
    uint32_t pad_cols = (cols + 63u) & ~63u, ct = pad_cols >> 6;
    for (uint32_t m = 0; m < m_tok; m++) {
        if (pad_cols > cols) memset(x_work + cols, 0, (size_t)(pad_cols - cols) * 4u);
        memcpy(x_work, x_in + (size_t)m * cols, (size_t)cols * 4u);
        if (do_fwht >= 64u) {
            for (uint32_t off = 0; off < cols; off += do_fwht) host_fwht_n(x_work + off, do_fwht);
        } else if (do_fwht) {
            for (uint32_t cg = 0; cg < ct; cg++) host_fwht64(x_work + (cg << 6));
        }
        for (uint32_t cg = 0; cg < ct; cg++) {
            const float *xg = x_work + (cg << 6);
            float amax = 0.f;
            for (uint32_t i = 0; i < 64u; i++) {
                float v = xg[i]; if (!(v == v)) v = 0.f;
                float a = v < 0.f ? -v : v; if (a > amax) amax = a;
            }
            if (!(amax <= 3.4e38f)) amax = 3.4e38f;
            float xs = amax / 127.f, inv = (xs > 0.f) ? (1.f / xs) : 0.f;
            if (xs == 0.f) xs = 1.f;
            int32_t sx = 0;
            int8_t *xq = xq_all + ((size_t)m * ct + cg) * 64u;
            for (uint32_t i = 0; i < 64u; i++) {
                float v = xg[i]; if (!(v == v)) v = 0.f;
                float q = v * inv;
                if (q > 127.f) q = 127.f; else if (q < -128.f) q = -128.f;
                int8_t qi = (int8_t)(q >= 0.f ? (int)(q + 0.5f) : (int)(q - 0.5f));
                xq[i] = qi; sx += qi;
            }
            size_t idx = (size_t)m * ct + cg;
            xs_all[idx] = xs; bias_all[idx] = offset * (float)sx * xs;
        }
    }
}

typedef struct {
    int8_t *xq;
    float *xs, *bias;
} QuantActs;

static void quant_acts_free(QuantActs *q) { free(q->xq); free(q->xs); free(q->bias); }

static int quant_acts_make(const LinferGemmDesc *d, QuantActs *q) {
    uint32_t pad_cols = (d->cols + 63u) & ~63u;
    size_t tiles = (size_t)d->m_tokens * (pad_cols >> 6);
    q->xq = (int8_t *)malloc(tiles * 64u);
    q->xs = (float *)malloc(tiles * sizeof(float));
    q->bias = (float *)malloc(tiles * sizeof(float));
    float *work = (float *)calloc(pad_cols, sizeof(float));
    if (!q->xq || !q->xs || !q->bias || !work) { quant_acts_free(q); free(work); return ENOMEM; }
    quant_act_tiles(d->x_in, d->m_tokens, d->cols, d->had_block, d->offset, q->xq, q->xs, q->bias, work);
    free(work);
    return 0;
}

static int cpu_gemm_run(const LinferGemmDesc *d) {
    LinferBank *b = (LinferBank *)d->bank;
    uint8_t *tmp_w = NULL;
    const uint8_t *w_ptr;
    if (d->paged) {
        tmp_w = (uint8_t *)malloc((size_t)d->need_w);
        if (!tmp_w) return ENOMEM;
        int rc = odirect_read_span(b->fd, b->file_off + d->in_bank_off, b->file_size, tmp_w, d->need_w);
        if (rc) { free(tmp_w); return rc; }
        w_ptr = tmp_w;
    } else w_ptr = d->bank_ptr + d->in_bank_off;
    uint32_t ct = (d->cols + 63u) >> 6;
    if (d->fmt_tag == 7u && validate_nvfp4_tiles(w_ptr, (d->rows + 63u) >> 6, ct) != 0) {
        free(tmp_w);
        return EINVAL;
    }
    QuantActs q = {0};
    if (d->fmt_tag <= 3u) {
        int rc = quant_acts_make(d, &q);
        if (rc) { free(tmp_w); return rc; }
    }
    float *x_rot = NULL;
    const float *x_use = d->x_in;
    if (d->fmt_tag == 7u && d->had_block >= 64u) {
        size_t x_cnt = (size_t)d->m_tokens * d->cols;
        x_rot = (float *)malloc(x_cnt * sizeof(float));
        if (!x_rot) { free(tmp_w); return ENOMEM; }
        memcpy(x_rot, d->x_in, x_cnt * sizeof(float));
        for (uint32_t m = 0; m < d->m_tokens; ++m)
            for (uint32_t off = 0; off < d->cols; off += d->had_block)
                host_fwht_n(x_rot + (size_t)m * d->cols + off, d->had_block);
        x_use = x_rot;
    }
    uint32_t gb = 8u * d->bits, pb = 64u * gb, rows = d->rows, m_tokens = d->m_tokens;
    uint32_t tst = (d->fmt_tag == 7u) ? 2432u : (pb + 128u);
    HostGemmCtx ctx = { d->fmt_tag, d->cdsp_fmt, d->bits, gb, pb, tst, m_tokens, rows, d->cols,
                        ct, w_ptr, x_use, q.xs, q.bias, q.xq, d->y_out };
    if ((uint64_t)rows * d->cols * m_tokens < 262144ULL) {
        host_gemm_range(&ctx, 0u, rows);
    } else if (rows < 64u && m_tokens >= 4u) {
        GemmStealCtx sctx = { ctx, 1u, 4u, 0u };
        par_run((m_tokens + 3u) / 4u, host_gemm_steal_par, &sctx);
    } else {
        uint32_t step = (rows >= 8192u) ? 64u : (rows >= 512u) ? 16u : 4u;
        GemmStealCtx sctx = { ctx, 0u, step, 0u };
        par_run((rows + step - 1u) / step, host_gemm_steal_par, &sctx);
    }
    free(x_rot);
    quant_acts_free(&q);
    free(tmp_w);
    return 0;
}

static int linfer_cpu_gemm(const LinferGemmDesc *d, int *rc) {
    *rc = cpu_gemm_run(d);
    return 1;
}

static int linfer_cdsp_gemm(const LinferGemmDesc *d, int *rc) {
    if (!d->cdsp_h64 || !d->is_rpcmem || d->paged || d->fmt_tag > 3u || d->m_tokens < cdsp_m_threshold() ||
        (uint64_t)d->rows * d->cols < 4194304ULL) return 0;
    const char *opt = getenv("LINFER_CDSP_BATCH");
    int batched = (opt && !strcmp(opt, "1")) || d->m_tokens >= 3u;
    LinferBank *b = (LinferBank *)d->bank;
    *rc = rpc_projection(d->cdsp_h64, b->ptr, (uint32_t)((d->bank_bytes + 4095u) & ~4095ULL),
                         (uint32_t)d->in_bank_off, d->cdsp_fmt, d->had_block,
                         d->m_tokens, d->rows, d->cols, batched ? 8u : 1u, d->x_in, d->y_out);
    return 1;
}

#ifdef LINFER_ENABLE_CUDA
static int linfer_cuda_gemm(const LinferGemmDesc *d, int *rc) {
    const char *mib = getenv("LINFER_CUDA_MIB");
    if (!mib || d->cdsp_h64 || (d->fmt_tag > 3u && d->fmt_tag != 7u)) return 0;
    QuantActs q = {0};
    if ((*rc = quant_acts_make(d, &q))) return 1;
    *rc = cuda_projection(mib, (LinferBank *)d->bank, d->bank_id, d->in_bank_off, d->need_w, q.xq, q.xs, q.bias,
                          d->y_out, d->bits, d->rows, (d->cols + 63u) >> 6, d->m_tokens);
    quant_acts_free(&q);
    return 1;
}
#endif

LEAN_EXPORT lean_obj_res linfer_bank_gemm(uint64_t cdsp_h64, uint64_t src_bank_id, uint64_t in_bank_off, uint32_t fmt_tag, uint32_t m_tokens, uint32_t rows, uint32_t cols, uint32_t had_block, b_lean_obj_arg x_obj) {
    if (!lean_is_sarray(x_obj)) return linfer_err("x_f32 is not a ByteArray", EINVAL);
    if (!m_tokens || m_tokens > 4096u || !rows || rows > 300000u || !cols || cols > 65536u)
        return linfer_err("gemm shape rejected", EINVAL);
    if (fmt_tag > 7u || fmt_tag == 4u) return linfer_err("unsupported gemm fmt_tag", EINVAL);
    pthread_once(&g_gemm_once, gemm_init_once);
    uint64_t x_need = (uint64_t)m_tokens * cols * 4u, y_need = (uint64_t)m_tokens * rows * 4u;
    if (lean_sarray_size(x_obj) != x_need) return linfer_err("x_f32 byte length mismatch", EINVAL);
    uint32_t cdsp_fmt = (fmt_tag <= 3u) ? (3u - fmt_tag) : 0u;
    uint32_t bits = (fmt_tag == 7u) ? 7u : ((cdsp_fmt == 0u) ? 8u : (cdsp_fmt == 1u) ? 4u : (cdsp_fmt == 2u) ? 3u : 2u);
    float offset = (fmt_tag == 7u) ? 0.f : ((cdsp_fmt == 0u) ? -128.f : (cdsp_fmt == 1u) ? -8.f : (cdsp_fmt == 2u) ? -4.f : -1.5f);
    uint32_t pad_rows = (rows + 63u) & ~63u, ct = (cols + 63u) >> 6;
    uint64_t need_w = (fmt_tag == 7u) ? ((uint64_t)(pad_rows >> 6) * ct * 2432ULL)
                    : (fmt_tag <= 3u) ? ((uint64_t)(pad_rows >> 6) * ct * (512u * bits + 128u))
                                      : ((uint64_t)rows * cols * ((fmt_tag == 5u) ? 2u : 4u));
    LinferBank *b = bank_acquire(src_bank_id);
    if (!b) return linfer_err("invalid src_bank_id", EINVAL);
    if (in_bank_off > b->byte_len || need_w > b->byte_len - in_bank_off) {
        bank_release(b); return linfer_err("gemm weight slice out of bounds", EINVAL);
    }
    uint32_t eff_had = (fmt_tag == 7u && had_block >= 64u && (had_block & (had_block - 1u)) == 0u && (cols % had_block) == 0u)
                     ? had_block
                     : ((had_block == 64u && fmt_tag <= 2u) ? 64u : 0u);
    lean_object *y_ba = lean_alloc_sarray(1, (size_t)y_need, (size_t)y_need);
    LinferGemmDesc d = {
        .fmt_tag = fmt_tag, .cdsp_fmt = cdsp_fmt, .bits = bits,
        .had_block = eff_had,
        .m_tokens = m_tokens, .rows = rows, .cols = cols, .offset = offset,
        .bank = b, .bank_ptr = b->paged ? NULL : b->ptr, .bank_id = src_bank_id,
        .bank_bytes = b->byte_len, .bank_slot = (uint32_t)(b - g_banks),
        .in_bank_off = in_bank_off, .need_w = need_w,
        .x_in = (const float *)lean_sarray_cptr(x_obj), .y_out = (float *)lean_sarray_cptr(y_ba),
        .cdsp_h64 = cdsp_h64, .is_rpcmem = b->is_rpcmem, .paged = b->paged,
    };
    int rc = ENOTSUP;
    const LinferBackendVtable *used = linfer_backend_dispatch_gemm(&d, &rc);
    bank_release(b);
    if (!rc) return lean_io_result_mk_ok(y_ba);
    lean_dec_ref(y_ba);
    if (used && used->caps.kind == LINFER_BACKEND_CDSP) return cdsp_rc(rc);
    char what[96];
    snprintf(what, sizeof what, "%s gemm", used ? used->caps.name : "no backend for");
    return linfer_err(what, rc);
}

/* === Parallel Gated DeltaNet, Block-4 QSA Online Softmax, and Logits Argmax/NLL === */
typedef struct {
    uint32_t m_tok, nk, nv, hd, emit_all;
    float eps;
    const float *conv_out, *qn_all, *kn_all, *a_in, *b_in, *z_in, *alog, *dtb, *norm_w;
    float *core_out, *rec_out;
} DeltaNetCtx;

static inline float fast_softplus(float x) {
    return (x > 20.f) ? x : ((x < -20.f) ? expf(x) : log1pf(expf(x)));
}

static void deltanet_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const DeltaNetCtx *c = (const DeltaNetCtx *)vctx;
    uint32_t per = (c->nv + nth - 1u) / nth;
    uint32_t h0 = tid * per, h1 = (h0 + per < c->nv) ? (h0 + per) : c->nv;
    uint32_t hd = c->hd, hdd = hd * hd, key_dim = c->nk * hd, val_dim = c->nv * hd;
    uint32_t conv_dim = 2u * key_dim + val_dim, v_ratio = (c->nv / c->nk > 0u) ? (c->nv / c->nk) : 1u;
    size_t st = (size_t)c->nv * hdd;
    float *rec_work = c->emit_all ? (c->rec_out + (size_t)(c->m_tok - 1u) * st) : c->rec_out;
    float kv_mem[512], tok_v[512];
    for (uint32_t hv = h0; hv < h1; hv++) {
        uint32_t hk = hv / v_ratio; if (hk >= c->nk) hk = c->nk - 1u;
        float *rec = rec_work + (size_t)hv * hdd;
        float neg_exp_a = -expf(c->alog[hv]), dt_b = c->dtb[hv];
        for (uint32_t m = 0; m < c->m_tok; m++) {
            const float *qv = c->qn_all + ((size_t)m * c->nk + hk) * hd;
            const float *kv = c->kn_all + ((size_t)m * c->nk + hk) * hd;
            const float *vv = c->conv_out + (size_t)m * conv_dim + 2u * key_dim + (size_t)hv * hd;
            float beta = 1.f / (1.f + expf(-c->b_in[(size_t)m * c->nv + hv]));
            float decay = expf(neg_exp_a * fast_softplus(c->a_in[(size_t)m * c->nv + hv] + dt_b));
            for (uint32_t j = 0; j < hd; j++) {
                const float *rj = rec + (size_t)j * hd;
                float s = 0.f;
                for (uint32_t i = 0; i < hd; i++) s += (decay * rj[i]) * kv[i];
                kv_mem[j] = s;
            }
            float ss = 0.f;
            for (uint32_t j = 0; j < hd; j++) {
                float *rj = rec + (size_t)j * hd;
                float dj = (vv[j] - kv_mem[j]) * beta, oj = 0.f;
                for (uint32_t i = 0; i < hd; i++) {
                    float sn = decay * rj[i] + kv[i] * dj;
                    rj[i] = sn; oj += sn * qv[i];
                }
                tok_v[j] = oj; ss += oj * oj;
            }
            if (c->emit_all && m + 1u < c->m_tok)
                memcpy(c->rec_out + (size_t)m * st + (size_t)hv * hdd, rec, (size_t)hdd * sizeof(float));
            float inv = 1.f / sqrtf(ss / (float)hd + c->eps);
            const float *zv = c->z_in + (size_t)m * val_dim + (size_t)hv * hd;
            float *od = c->core_out + (size_t)m * val_dim + (size_t)hv * hd;
            for (uint32_t j = 0; j < hd; j++)
                od[j] = (tok_v[j] * inv * c->norm_w[j]) * (1.f / (1.f + expf(-zv[j])));
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_deltanet_step(uint32_t m_tok, uint32_t nk, uint32_t nv, uint32_t hd_raw, double eps, b_lean_obj_arg conv_obj, b_lean_obj_arg a_obj, b_lean_obj_arg b_obj, b_lean_obj_arg z_obj, b_lean_obj_arg alog_obj, b_lean_obj_arg dtb_obj, b_lean_obj_arg norm_obj, b_lean_obj_arg rec_obj) {
    if (!lean_is_sarray(conv_obj) || !lean_is_sarray(a_obj) || !lean_is_sarray(b_obj) || !lean_is_sarray(z_obj) ||
        !lean_is_sarray(alog_obj) || !lean_is_sarray(dtb_obj) || !lean_is_sarray(norm_obj) || !lean_is_sarray(rec_obj))
        return linfer_err("deltanet arg is not ByteArray", EINVAL);
    if ((hd_raw >> 17) != 0u) return linfer_err("deltanet flags rejected", EINVAL);
    uint32_t emit_all = (hd_raw >> 16) & 1u, hd = hd_raw & 0xFFFFu;
    if (!m_tok || m_tok > (emit_all ? 8u : 4096u) || !nk || nk > 128u || nv < nk || nv > 256u || !hd || hd > 512u || !(eps > 0.0))
        return linfer_err("deltanet shape rejected", EINVAL);
    uint64_t kd = (uint64_t)nk * hd, vd = (uint64_t)nv * hd, cd = 2ULL * kd + vd, st = (uint64_t)nv * hd * hd;
    if (lean_sarray_size(conv_obj) != m_tok * cd * 4ULL || lean_sarray_size(a_obj) != (uint64_t)m_tok * nv * 4ULL ||
        lean_sarray_size(b_obj) != (uint64_t)m_tok * nv * 4ULL || lean_sarray_size(z_obj) != m_tok * vd * 4ULL ||
        lean_sarray_size(alog_obj) != (uint64_t)nv * 4ULL || lean_sarray_size(dtb_obj) != (uint64_t)nv * 4ULL ||
        lean_sarray_size(norm_obj) != (uint64_t)hd * 4ULL || lean_sarray_size(rec_obj) != st * 4ULL)
        return linfer_err("deltanet byte size mismatch", EINVAL);
    float *qkn = (float *)malloc((size_t)(2ULL * m_tok * kd) * sizeof(float));
    if (!qkn) return linfer_err("deltanet qkn alloc failed", ENOMEM);
    float *qn_all = qkn, *kn_all = qkn + (size_t)(m_tok * kd);
    const float *conv_in = (const float *)lean_sarray_cptr(conv_obj);
    float inv_sq = 1.f / sqrtf((float)hd), feps = (float)eps;
    for (uint32_t m = 0; m < m_tok; m++) {
        const float *cm = conv_in + (size_t)m * cd;
        for (uint32_t hk = 0; hk < nk; hk++) {
            const float *qs = cm + (size_t)hk * hd, *ks = cm + kd + (size_t)hk * hd;
            float sq = 0.f, sk = 0.f;
            for (uint32_t i = 0; i < hd; i++) { sq += qs[i] * qs[i]; sk += ks[i] * ks[i]; }
            float iq = inv_sq / sqrtf(sq + feps), ik = 1.f / sqrtf(sk + feps);
            float *qd = qn_all + ((size_t)m * nk + hk) * hd, *kd_p = kn_all + ((size_t)m * nk + hk) * hd;
            for (uint32_t i = 0; i < hd; i++) { qd[i] = qs[i] * iq; kd_p[i] = ks[i] * ik; }
        }
    }
    uint64_t n_snaps = emit_all ? m_tok : 1ULL;
    size_t out_bytes = (size_t)((m_tok * vd + n_snaps * st) * 4ULL);
    lean_object *out_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    float *core_out = (float *)lean_sarray_cptr(out_ba), *rec_out = core_out + (size_t)(m_tok * vd);
    memcpy(rec_out + (size_t)((n_snaps - 1ULL) * st), lean_sarray_cptr(rec_obj), (size_t)(st * 4ULL));
    DeltaNetCtx ctx = { m_tok, nk, nv, hd, emit_all, feps, conv_in, qn_all, kn_all,
                        (const float *)lean_sarray_cptr(a_obj), (const float *)lean_sarray_cptr(b_obj),
                        (const float *)lean_sarray_cptr(z_obj), (const float *)lean_sarray_cptr(alog_obj),
                        (const float *)lean_sarray_cptr(dtb_obj), (const float *)lean_sarray_cptr(norm_obj),
                        core_out, rec_out };
    par_run(nv, deltanet_par, &ctx);
    free(qkn);
    return lean_io_result_mk_ok(out_ba);
}

typedef struct {
    uint32_t m_tok, nq, nkv, hd, rdim, tot_kv;
    float eps, scale;
    const float *qg, *qn, *cs, *kc, *vc;
    const uint8_t *mask;
    float *out;
} QsaCtx;

static void qsa_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const QsaCtx *c = (const QsaCtx *)vctx;
    uint32_t jobs = c->m_tok * c->nq, per = (jobs + nth - 1u) / nth;
    uint32_t j0 = tid * per, j1 = (j0 + per < jobs) ? (j0 + per) : jobs;
    uint32_t hd = c->hd, half = c->rdim >> 1, q_tot = c->nq * hd, kv_tot = c->nkv * hd;
    uint32_t kv_grp = (c->nq / c->nkv > 0u) ? (c->nq / c->nkv) : 1u;
    float q_rot[1024], acc[1024];
    for (uint32_t jb = j0; jb < j1; jb++) {
        uint32_t m = jb / c->nq, hq = jb % c->nq;
        uint32_t hkv = hq / kv_grp; if (hkv >= c->nkv) hkv = c->nkv - 1u;
        const float *q_raw = c->qg + ((size_t)m * c->nq + hq) * (2u * hd), *g_raw = q_raw + hd;
        float ss = 0.f;
        for (uint32_t i = 0; i < hd; i++) ss += q_raw[i] * q_raw[i];
        float inv = 1.f / sqrtf(ss / (float)hd + c->eps);
        for (uint32_t i = 0; i < hd; i++) q_rot[i] = q_raw[i] * inv * (1.f + c->qn[i]);
        const float *cm = c->cs + (size_t)m * c->rdim, *sm = cm + half;
        for (uint32_t k = 0; k < half; k++) {
            float x1 = q_rot[k], x2 = q_rot[k + half];
            q_rot[k] = x1 * cm[k] - x2 * sm[k];
            q_rot[k + half] = x2 * cm[k] + x1 * sm[k];
        }
        float m_run = 0.f, l_run = 0.f;
        int has_any = 0;
        for (uint32_t i = 0; i < hd; i++) acc[i] = 0.f;
        const uint8_t *mm = c->mask + (size_t)m * c->tot_kv;
        for (uint32_t p = 0; p < c->tot_kv; p++) {
            if (!mm[p]) continue;
            const float *kp = c->kc + (size_t)p * kv_tot + (size_t)hkv * hd;
            const float *vp = c->vc + (size_t)p * kv_tot + (size_t)hkv * hd;
            float dot = 0.f;
            for (uint32_t i = 0; i < hd; i++) dot += q_rot[i] * kp[i];
            float sc = dot * c->scale;
            if (!has_any) {
                m_run = sc; l_run = 1.f; has_any = 1;
                for (uint32_t i = 0; i < hd; i++) acc[i] = vp[i];
            } else {
                float mn = (sc > m_run) ? sc : m_run;
                float alpha = expf(m_run - mn), pw = expf(sc - mn);
                m_run = mn; l_run = l_run * alpha + pw;
                for (uint32_t i = 0; i < hd; i++) acc[i] = acc[i] * alpha + pw * vp[i];
            }
        }
        float inv_l = (l_run > 0.f) ? (1.f / l_run) : 0.f;
        float *od = c->out + (size_t)m * q_tot + (size_t)hq * hd;
        for (uint32_t i = 0; i < hd; i++)
            od[i] = acc[i] * inv_l * (1.f / (1.f + expf(-g_raw[i])));
    }
}

LEAN_EXPORT lean_obj_res linfer_qsa_attend(uint32_t m_tok, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rdim, uint32_t tot_kv, double eps, b_lean_obj_arg qg_obj, b_lean_obj_arg qn_obj, b_lean_obj_arg cs_obj, b_lean_obj_arg kc_obj, b_lean_obj_arg vc_obj, b_lean_obj_arg mask_obj) {
    if (!lean_is_sarray(qg_obj) || !lean_is_sarray(qn_obj) || !lean_is_sarray(cs_obj) ||
        !lean_is_sarray(kc_obj) || !lean_is_sarray(vc_obj) || !lean_is_sarray(mask_obj))
        return linfer_err("qsa arg is not ByteArray", EINVAL);
    if (!m_tok || m_tok > 4096u || !nq || nq > 128u || !nkv || nkv > nq || hd < 2u || hd > 1024u ||
        rdim > hd || (rdim & 1u) || !tot_kv || tot_kv > 262144u || !(eps > 0.0))
        return linfer_err("qsa shape rejected", EINVAL);
    uint64_t qt = (uint64_t)nq * hd, kvt = (uint64_t)nkv * hd;
    if (lean_sarray_size(qg_obj) != m_tok * 2ULL * qt * 4ULL || lean_sarray_size(qn_obj) != (uint64_t)hd * 4ULL ||
        lean_sarray_size(cs_obj) != (uint64_t)m_tok * rdim * 4ULL || lean_sarray_size(kc_obj) != tot_kv * kvt * 4ULL ||
        lean_sarray_size(vc_obj) != tot_kv * kvt * 4ULL || lean_sarray_size(mask_obj) != (uint64_t)m_tok * tot_kv)
        return linfer_err("qsa byte size mismatch", EINVAL);
    size_t out_bytes = (size_t)(m_tok * qt * 4ULL);
    lean_object *out_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    QsaCtx ctx = { m_tok, nq, nkv, hd, rdim, tot_kv, (float)eps, 1.f / sqrtf((float)hd),
                   (const float *)lean_sarray_cptr(qg_obj), (const float *)lean_sarray_cptr(qn_obj),
                   (const float *)lean_sarray_cptr(cs_obj), (const float *)lean_sarray_cptr(kc_obj),
                   (const float *)lean_sarray_cptr(vc_obj), lean_sarray_cptr(mask_obj),
                   (float *)lean_sarray_cptr(out_ba) };
    par_run(m_tok * nq, qsa_par, &ctx);
    return lean_io_result_mk_ok(out_ba);
}

typedef struct {
    uint32_t m_tok, vocab, mode;
    const float *logits;
    const uint32_t *targets;
    uint32_t *argmax_out;
    double *nll_out;
} LogitsEvalCtx;

static void logits_eval_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const LogitsEvalCtx *c = (const LogitsEvalCtx *)vctx;
    uint32_t per = (c->m_tok + nth - 1u) / nth;
    uint32_t m0 = tid * per, m1 = (m0 + per < c->m_tok) ? (m0 + per) : c->m_tok;
    for (uint32_t m = m0; m < m1; m++) {
        const float *row = c->logits + (size_t)m * c->vocab;
        /* Disjoint workers publish row-local failure sentinels. Neither is a
           valid result and the caller checks every row before returning. */
        uint32_t best = 0u;
        float peak = row[0];
        for (uint32_t v = 0u; v < c->vocab; v++) {
            if (!isfinite(row[v])) { best = UINT32_MAX; break; }
            if (row[v] > peak) { best = v; peak = row[v]; }
        }
        if (c->mode == 0u) {
            c->argmax_out[m] = best;
        } else if (best == UINT32_MAX || c->targets[m] >= c->vocab) {
            c->nll_out[m] = -1.0;
        } else {
            double mx = (double)peak;
            double lse = 0.0;
            for (uint32_t v = 0u; v < c->vocab; v++) lse += exp((double)row[v] - mx);
            c->nll_out[m] = (mx - (double)row[c->targets[m]]) + log(lse);
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_logits_eval(uint32_t m_tok, uint32_t vocab, uint32_t mode, b_lean_obj_arg logits_obj, b_lean_obj_arg tgt_obj) {
    if (!lean_is_sarray(logits_obj) || !lean_is_sarray(tgt_obj))
        return linfer_err("logits_eval arg is not ByteArray", EINVAL);
    if (!m_tok || m_tok > 4096u || vocab < 2u || vocab > 1000000u || mode > 2u)
        return linfer_err("logits_eval shape rejected", EINVAL);
    if (lean_sarray_size(logits_obj) != (uint64_t)m_tok * vocab * 4ULL)
        return linfer_err("logits_eval byte size mismatch", EINVAL);
    if (mode != 0u && lean_sarray_size(tgt_obj) != (uint64_t)m_tok * 4ULL)
        return linfer_err("logits_eval targets byte size mismatch", EINVAL);
    if (mode == 0u) {
        lean_object *ba = lean_alloc_sarray(1, (size_t)m_tok * 4u, (size_t)m_tok * 4u);
        LogitsEvalCtx ctx = { m_tok, vocab, 0u, (const float *)lean_sarray_cptr(logits_obj),
                              NULL, (uint32_t *)lean_sarray_cptr(ba), NULL };
        par_run(m_tok, logits_eval_par, &ctx);
        for (uint32_t m = 0; m < m_tok; m++) {
            if (ctx.argmax_out[m] >= vocab) {
                lean_dec_ref(ba);
                return linfer_err("logits_eval nonfinite logit", EDOM);
            }
        }
        return lean_io_result_mk_ok(ba);
    } else {
        double *nlls = (double *)calloc(m_tok, sizeof(double));
        if (!nlls) return linfer_err("logits_eval alloc failed", ENOMEM);
        LogitsEvalCtx ctx = { m_tok, vocab, 1u, (const float *)lean_sarray_cptr(logits_obj),
                              (const uint32_t *)lean_sarray_cptr(tgt_obj), NULL, nlls };
        par_run(m_tok, logits_eval_par, &ctx);
        double total = 0.0;
        for (uint32_t m = 0; m < m_tok; m++) {
            if (!isfinite(nlls[m]) || nlls[m] < 0.0) {
                free(nlls);
                return linfer_err("logits_eval invalid target or nonfinite score", EDOM);
            }
            total += nlls[m];
        }
        /* Diagnostic mode adds the validated rows used in this same reduction. */
        size_t bytes = 8u + (mode == 2u ? (size_t)m_tok * 8u : 0u);
        lean_object *ba = lean_alloc_sarray(1, bytes, bytes);
        memcpy(lean_sarray_cptr(ba), &total, 8u);
        if (mode == 2u) memcpy(lean_sarray_cptr(ba) + 8u, nlls, bytes - 8u);
        free(nlls);
        return lean_io_result_mk_ok(ba);
    }
}

static uint32_t g_telem_phase, g_telem_tps10, g_telem_tokens;

LEAN_EXPORT lean_obj_res linfer_telemetry_set(uint32_t phase, uint32_t tps10, uint32_t tokens) {
    __atomic_store_n(&g_telem_tps10, tps10, __ATOMIC_RELAXED);
    __atomic_store_n(&g_telem_tokens, tokens, __ATOMIC_RELAXED);
    __atomic_store_n(&g_telem_phase, phase, __ATOMIC_RELEASE);
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_telemetry_get(uint32_t tag) {
    (void)tag;
    uint32_t snap[3];
    snap[0] = __atomic_load_n(&g_telem_phase, __ATOMIC_ACQUIRE);
    snap[1] = __atomic_load_n(&g_telem_tps10, __ATOMIC_RELAXED);
    snap[2] = __atomic_load_n(&g_telem_tokens, __ATOMIC_RELAXED);
    lean_object *ba = lean_alloc_sarray(1, 12u, 12u);
    memcpy(lean_sarray_cptr(ba), snap, 12u);
    return lean_io_result_mk_ok(ba);
}

/* === Unboxed Hyper-Connections, Causal Conv1d, and Parallel Routed MoE === */
typedef struct {
    uint32_t op, m_tok, hc, dim;
    float eps;
    const float *a, *b, *c;
    float *out;
} HyperOpCtx;

static void hyper_op_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const HyperOpCtx *x = (const HyperOpCtx *)vctx;
    uint32_t hc = x->hc, dim = x->dim, hcw = hc * dim;
    float hcf = (float)hc, inv_hc = 1.f / hcf;
    if (x->op == 0u) {
        uint32_t tot = x->m_tok * hc, per = (tot + nth - 1u) / nth;
        uint32_t g0 = tid * per, g1 = (g0 + per < tot) ? (g0 + per) : tot;
        for (uint32_t g = g0; g < g1; g++) {
            uint32_t s = g % hc;
            const float *src = x->a + (size_t)g * dim, *w = x->b + (size_t)s * dim;
            float *dst = x->out + (size_t)g * dim, ss = 0.f;
            for (uint32_t i = 0; i < dim; i++) ss += src[i] * src[i];
            float inv = 1.f / sqrtf(ss / (float)dim + x->eps);
            for (uint32_t i = 0; i < dim; i++) dst[i] = src[i] * inv * (1.f + w[i]);
        }
    } else if (x->op == 1u) {
        uint32_t per = (x->m_tok + nth - 1u) / nth;
        uint32_t m0 = tid * per, m1 = (m0 + per < x->m_tok) ? (m0 + per) : x->m_tok;
        for (uint32_t m = m0; m < m1; m++) {
            const float *nr = x->a + (size_t)m * hcw, *up = x->b + (size_t)m * hcw;
            float *dst = x->out + (size_t)m * dim;
            for (uint32_t i = 0; i < dim; i++) dst[i] = 0.f;
            for (uint32_t s = 0; s < hc; s++) {
                const float *ns = nr + (size_t)s * dim, *us = up + (size_t)s * dim;
                for (uint32_t i = 0; i < dim; i++)
                    dst[i] += (1.f / (1.f + expf(-us[i]))) * ns[i];
            }
            for (uint32_t i = 0; i < dim; i++) dst[i] *= inv_hc;
        }
    } else if (x->op == 2u) {
        uint32_t per = (x->m_tok + nth - 1u) / nth;
        uint32_t m0 = tid * per, m1 = (m0 + per < x->m_tok) ? (m0 + per) : x->m_tok;
        for (uint32_t m = m0; m < m1; m++) {
            const float *hy = x->a + (size_t)m * hcw, *br = x->b + (size_t)m * dim, *ij = x->c + (size_t)m * hc;
            float *dst = x->out + (size_t)m * hcw;
            for (uint32_t s = 0; s < hc; s++) {
                float ws = 2.f / (1.f + expf(-ij[s] * inv_hc));
                const float *hs = hy + (size_t)s * dim;
                float *ds = dst + (size_t)s * dim;
                for (uint32_t i = 0; i < dim; i++) ds[i] = hs[i] + ws * br[i];
            }
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_hyper_op(uint32_t op, uint32_t m_tok, uint32_t hc, uint32_t dim, double eps, b_lean_obj_arg a_obj, b_lean_obj_arg b_obj, b_lean_obj_arg c_obj) {
    if (!lean_is_sarray(a_obj) || !lean_is_sarray(b_obj) || !lean_is_sarray(c_obj))
        return linfer_err("hyper_op arg is not ByteArray", EINVAL);
    if (op > 5u || !m_tok || m_tok > 4096u || !hc || hc > 16u || !dim || dim > 65536u)
        return linfer_err("hyper_op shape rejected", EINVAL);
    uint64_t hcw = (uint64_t)hc * dim, md = (uint64_t)m_tok * dim, mhcw = (uint64_t)m_tok * hcw;
    uint64_t out_elems = 0;
    if (op == 0u) {
        if (!(eps > 0.0) || lean_sarray_size(a_obj) != mhcw * 4ULL || lean_sarray_size(b_obj) != hcw * 4ULL)
            return linfer_err("hyper_op(0) byte size mismatch", EINVAL);
        out_elems = mhcw;
    } else if (op == 1u) {
        if (lean_sarray_size(a_obj) != mhcw * 4ULL || lean_sarray_size(b_obj) != mhcw * 4ULL)
            return linfer_err("hyper_op(1) byte size mismatch", EINVAL);
        out_elems = md;
    } else if (op == 2u) {
        if (lean_sarray_size(a_obj) != mhcw * 4ULL || lean_sarray_size(b_obj) != md * 4ULL ||
            lean_sarray_size(c_obj) != (uint64_t)m_tok * hc * 4ULL)
            return linfer_err("hyper_op(2) byte size mismatch", EINVAL);
        out_elems = mhcw;
    } else if (op == 3u) {
        if (lean_sarray_size(a_obj) != md * 4ULL) return linfer_err("hyper_op(3) byte size mismatch", EINVAL);
        out_elems = md;
    } else if (op == 4u) {
        if (lean_sarray_size(a_obj) != md * 4ULL || lean_sarray_size(b_obj) != md * 4ULL)
            return linfer_err("hyper_op(4) byte size mismatch", EINVAL);
        out_elems = md;
    } else {
        if (lean_sarray_size(a_obj) != mhcw * 4ULL || lean_sarray_size(b_obj) != md * 4ULL)
            return linfer_err("hyper_op(5) byte size mismatch", EINVAL);
        out_elems = mhcw;
    }
    size_t out_bytes = (size_t)(out_elems * 4ULL);
    lean_object *out_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    const float *a = (const float *)lean_sarray_cptr(a_obj), *b = (const float *)lean_sarray_cptr(b_obj);
    const float *c = (const float *)lean_sarray_cptr(c_obj);
    float *out = (float *)lean_sarray_cptr(out_ba);
    if (op <= 2u) {
        HyperOpCtx ctx = { op, m_tok, hc, dim, (float)eps, a, b, c, out };
        par_run((op == 0u) ? (m_tok * hc) : m_tok, hyper_op_par, &ctx);
    } else if (op == 3u) {
        float inv_hc = 1.f / (float)hc;
        for (size_t i = 0; i < (size_t)md; i++) { float v = a[i] * inv_hc; out[i] = v / (1.f + expf(-v)); }
    } else if (op == 4u) {
        for (size_t i = 0; i < (size_t)md; i++) { float g = a[i]; out[i] = (g / (1.f + expf(-g))) * b[i]; }
    } else {
        for (uint32_t m = 0; m < m_tok; m++)
            for (uint32_t s = 0; s < hc; s++)
                for (uint32_t i = 0; i < dim; i++)
                    out[((size_t)m * hc + s) * dim + i] = a[((size_t)m * hc + s) * dim + i] + b[(size_t)m * dim + i];
    }
    return lean_io_result_mk_ok(out_ba);
}

typedef struct {
    uint32_t m_tok, ch, ker, dil, silu, hist_need, h_steps;
    const float *hist, *x, *w;
    float *out;
} Conv1dCtx;

static inline float conv_seq_at(const Conv1dCtx *c, uint32_t t, uint32_t col) {
    if (t < c->hist_need) {
        if (t + c->h_steps < c->hist_need) return 0.f;
        return c->hist[(size_t)(t + c->h_steps - c->hist_need) * c->ch + col];
    }
    return c->x[(size_t)(t - c->hist_need) * c->ch + col];
}

static void conv1d_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const Conv1dCtx *c = (const Conv1dCtx *)vctx;
    uint32_t per = (c->ch + nth - 1u) / nth;
    uint32_t c0 = tid * per, c1 = (c0 + per < c->ch) ? (c0 + per) : c->ch;
    for (uint32_t m = 0; m < c->m_tok; m++) {
        uint32_t cur = c->hist_need + m;
        float *dst = c->out + (size_t)m * c->ch;
        for (uint32_t col = c0; col < c1; col++) {
            const float *wc = c->w + (size_t)col * c->ker;
            float acc = 0.f;
            for (uint32_t k = 0; k < c->ker; k++)
                acc += conv_seq_at(c, cur - (c->ker - 1u - k) * c->dil, col) * wc[k];
            dst[col] = c->silu ? (acc / (1.f + expf(-acc))) : acc;
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_causal_conv1d(uint32_t m_tok, uint32_t ch, uint32_t ker, uint32_t dil, uint32_t silu, b_lean_obj_arg hist_obj, b_lean_obj_arg x_obj, b_lean_obj_arg w_obj) {
    if (!lean_is_sarray(hist_obj) || !lean_is_sarray(x_obj) || !lean_is_sarray(w_obj))
        return linfer_err("causal_conv1d arg is not ByteArray", EINVAL);
    if (!m_tok || m_tok > 4096u || !ch || ch > 65536u || !ker || ker > 16u || !dil || dil > 16u)
        return linfer_err("causal_conv1d shape rejected", EINVAL);
    uint64_t row_b = (uint64_t)ch * 4ULL, h_b = lean_sarray_size(hist_obj);
    if (h_b % row_b != 0ULL || (h_b / row_b) > 256ULL)
        return linfer_err("causal_conv1d hist size rejected", EINVAL);
    if (lean_sarray_size(x_obj) != (uint64_t)m_tok * row_b || lean_sarray_size(w_obj) != (uint64_t)ch * ker * 4ULL)
        return linfer_err("causal_conv1d x/w byte size mismatch", EINVAL);
    uint32_t hist_need = (ker - 1u) * dil, h_steps = (uint32_t)(h_b / row_b);
    size_t out_bytes = (size_t)((uint64_t)(m_tok + hist_need) * row_b);
    lean_object *out_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    float *out = (float *)lean_sarray_cptr(out_ba), *nhist = out + (size_t)m_tok * ch;
    Conv1dCtx ctx = { m_tok, ch, ker, dil, silu ? 1u : 0u, hist_need, h_steps,
                      (const float *)lean_sarray_cptr(hist_obj), (const float *)lean_sarray_cptr(x_obj),
                      (const float *)lean_sarray_cptr(w_obj), out };
    par_run((ch >= 256u) ? (ch / 64u) : 1u, conv1d_par, &ctx);
    for (uint32_t t = 0; t < hist_need; t++) {
        uint32_t st = m_tok + t;
        for (uint32_t col = 0; col < ch; col++) nhist[(size_t)t * ch + col] = conv_seq_at(&ctx, st, col);
    }
    return lean_io_result_mk_ok(out_ba);
}

typedef struct {
    const LinferBank *b_gu, *b_dn;
    uint64_t gu_off, dn_off, gu_one, dn_one;
    uint32_t fmt_tag, cdsp_fmt, bits, gb, pb, tst, do_fwht, h_dim, ei, num_active;
    float offset;
    const uint32_t *active_eids, *hit_off, *hit_m;
    const int8_t *xq_in;
    const float *xs_in, *bias_in;
    float *hit_dn_out;
    int err_rc;
    uint32_t next_ai;
} MoeRoutedCtx;

/* At most eight ways per set. Conflicting in-flight requests use private
   scratch instead of blocking or observing a partially populated entry. */
static ExpertSlot *moe_cache_claim(const MoeRoutedCtx *c, uint64_t gu, uint64_t dn, int *hit) {
    ExpertCache *a = c->b_gu->cache;
    *hit = 0;
    if (!a) return NULL;
    ExpertSlot *best = NULL;
    pthread_mutex_lock(&g_bank_mu);
    if (c->b_dn->paged && c->gu_one == a->gu_bytes && c->dn_one == a->dn_bytes) {
        size_t sets = (a->stats[0] + 7) / 8;
        for (size_t i = (gu / a->gu_bytes) % sets; i < a->stats[0]; i += sets) {
            ExpertSlot *s = &a->slots[i];
            if (s->down == c->b_dn && s->gen == c->b_dn->gen && s->gu_off == gu && s->dn_off == dn) {
                best = s->busy ? NULL : s;
                *hit = best != NULL;
                break;
            }
            if (!s->busy && (!best || !s->down ||
                             (best->down && ((a->stats[0] >= 8u && s->freq < best->freq) ||
                                             ((a->stats[0] < 8u || s->freq == best->freq) && s->recent < best->recent))))) best = s;
        }
        /* During wide prefill sweeps where one layer's working set exceeds half
           the multi-layer bank cache, serve hits and fill empty cold slots
           without churning occupied slots in cyclic order. */
        if (!*hit && best && best->down && (size_t)c->num_active * 2u > a->stats[0]) best = NULL;
    }
    if (!best) {
        a->stats[4]++;
    } else {
        uint32_t next_freq = 1u;
        if (*hit) {
            a->stats[1]++;
            a->stats[5] += a->gu_bytes + a->dn_bytes;
            next_freq = (best->freq < 65535u) ? (best->freq + 1u) : 65535u;
        } else {
            a->stats[2]++;
            if (best->down) a->stats[3]++;
            if ((a->stats[2] & 4095u) == 0u) {
                for (size_t j = 0; j < a->stats[0]; ++j) a->slots[j].freq >>= 1;
            }
        }
        *best = (ExpertSlot){ c->b_dn, c->b_dn->gen, 1, next_freq, gu, dn, ++a->clock };
    }
    pthread_mutex_unlock(&g_bank_mu);
    return best;
}

static void moe_cache_release(ExpertSlot *s, int valid) {
    pthread_mutex_lock(&g_bank_mu);
    if (!valid) s->down = NULL;
    s->busy = 0;
    pthread_mutex_unlock(&g_bank_mu);
}

/* Private to a worker invocation, reused for all its active experts. */
static uint8_t *moe_weight_scratch(size_t len) {
#if defined(__linux__) && defined(O_DIRECT)
    if (len % LINFER_PAGE == 0) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, LINFER_PAGE, len) == 0) return ptr;
    }
#endif
    return malloc(len);
}

static int moe_read_expert(const LinferBank *bank, uint64_t off, uint8_t *dst, size_t len) {
    if (bank->file_size > (uint64_t)INT64_MAX - 4095ULL) return EOVERFLOW;
    if (bank->file_off > bank->file_size || bank->byte_len > bank->file_size - bank->file_off ||
        off > bank->byte_len || len > bank->byte_len - off) return EIO;
    uint64_t pos = bank->file_off + off;
#if defined(__linux__) && defined(O_DIRECT)
    /* Only exclusively leased RAM can be the direct destination, never rpcmem or Lean arrays. */
    if ((pos | (uintptr_t)dst | len) % LINFER_PAGE == 0) {
        while (len) {
            size_t ask = len < (4u << 20) ? len : (4u << 20);
            ssize_t n = pread(bank->fd, dst, ask, (off_t)pos);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) return errno;
            if (n == 0) return EIO;
            pos += (size_t)n;
            dst += n;
            len -= (size_t)n;
            if (len % LINFER_PAGE != 0) break; /* short read left an unaligned suffix */
        }
        if (!len) return 0;
    }
#endif
    return odirect_read_span(bank->fd, pos, bank->file_size, dst, len);
}

/* Private activation storage for one Qwen4 decode hit. The completed
   gate/up projection doubles as quantization work space after SwiGLU. */
enum { MOE_LOCAL_EI = 512 };
typedef struct {
    float f[3 * MOE_LOCAL_EI + 2 * (MOE_LOCAL_EI / 64)];
    int8_t q[MOE_LOCAL_EI];
} MoeLocalScratch;
_Static_assert(sizeof(MoeLocalScratch) <= 12 * 1024, "MoE worker stack budget");

static void moe_routed_par(const void *vctx, uint32_t tid, uint32_t nth) {
    MoeRoutedCtx *c = (MoeRoutedCtx *)vctx;
    int steal = nth > 1u;
    uint32_t per = (c->num_active + nth - 1u) / nth;
    uint32_t a0 = steal ? 0u : (tid * per);
    uint32_t a1 = steal ? c->num_active : ((a0 + per < c->num_active) ? (a0 + per) : c->num_active);
    if (a0 >= a1) return;
    uint32_t gu_rows = 2u * c->ei, ct_h = c->h_dim >> 6, ct_ei = c->ei >> 6;
    uint32_t max_hm = 0;
    for (uint32_t ai = a0; ai < a1; ai++) {
        uint32_t eid = c->active_eids[ai], hm = c->hit_off[eid + 1u] - c->hit_off[eid];
        if (hm > max_hm) max_hm = hm;
    }
    if (max_hm == 0u) return;
    uint8_t *gu_tmp = NULL, *dn_tmp = NULL;
    MoeLocalScratch local;
    float *gu_y = local.f;
    int8_t *mid_xq = local.q;
    void *heap = NULL;
    size_t gather = max_hm > 1 ? max_hm : 0;
    if (gather || c->ei > MOE_LOCAL_EI) {
        /* FFI bounds both channel counts by 16384. Compute the combined
           float and byte regions in uint64_t before narrowing any offsets. */
        uint64_t nf = (uint64_t)max_hm * (3u * c->ei + 2u * ct_ei) + (uint64_t)gather * 2u * ct_h;
        uint64_t nq = (uint64_t)max_hm * c->ei + (uint64_t)gather * c->h_dim;
        if (nq > PTRDIFF_MAX || nf > (PTRDIFF_MAX - nq) / sizeof(float)) {
            __atomic_store_n(&c->err_rc, EOVERFLOW, __ATOMIC_RELAXED);
            return;
        }
        heap = malloc((size_t)(nf * sizeof(float) + nq));
        if (!heap) {
            __atomic_store_n(&c->err_rc, ENOMEM, __ATOMIC_RELAXED);
            return;
        }
        gu_y = (float *)heap;
        mid_xq = (int8_t *)(gu_y + nf);
    }
    float *mid_f = gu_y + (size_t)max_hm * gu_rows;
    float *mid_xs = mid_f + (size_t)max_hm * c->ei;
    float *mid_bs = mid_xs + (size_t)max_hm * ct_ei;
    float *sub_xs = mid_bs + (size_t)max_hm * ct_ei;
    float *sub_bs = sub_xs + gather * ct_h;
    int8_t *sub_xq = mid_xq + (size_t)max_hm * c->ei;
    for (uint32_t cur = a0; ; ) {
        uint32_t ai = steal ? __atomic_fetch_add(&c->next_ai, 1u, __ATOMIC_RELAXED) : cur++;
        if (ai >= a1 || (steal && __atomic_load_n(&c->err_rc, __ATOMIC_RELAXED) != 0)) break;
        uint32_t eid = c->active_eids[ai], h0 = c->hit_off[eid], hm = c->hit_off[eid + 1u] - h0;
        uint64_t gu = c->gu_off + (uint64_t)eid * c->gu_one;
        uint64_t dn = c->dn_off + (uint64_t)eid * c->dn_one;
        int hit;
        ExpertSlot *slot = moe_cache_claim(c, gu, dn, &hit);
        uint8_t *gu_w, *dn_w;
        if (slot) {
            ExpertCache *a = c->b_gu->cache;
            gu_w = (uint8_t *)a + a->payload + (size_t)(slot - a->slots) * a->stride;
            dn_w = gu_w + a->dn_start;
        } else {
            if (c->b_gu->paged && !gu_tmp) gu_tmp = moe_weight_scratch((size_t)c->gu_one);
            if (c->b_dn->paged && !dn_tmp) dn_tmp = moe_weight_scratch((size_t)c->dn_one);
            gu_w = c->b_gu->paged ? gu_tmp : c->b_gu->ptr + gu;
            dn_w = c->b_dn->paged ? dn_tmp : c->b_dn->ptr + dn;
        }
        int rc = gu_w && dn_w ? 0 : ENOMEM;
        if (!rc && !hit && c->b_gu->paged) rc = moe_read_expert(c->b_gu, gu, gu_w, (size_t)c->gu_one);
        if (!rc && !hit && c->b_dn->paged) rc = moe_read_expert(c->b_dn, dn, dn_w, (size_t)c->dn_one);
        if (!rc && c->fmt_tag == 7u) {
            rc = validate_nvfp4_tiles(gu_w, gu_rows >> 6, ct_h);
            if (!rc) rc = validate_nvfp4_tiles(dn_w, c->h_dim >> 6, ct_ei);
        }
        if (rc) {
            if (slot) moe_cache_release(slot, 0);
            __atomic_store_n(&c->err_rc, rc, __ATOMIC_RELAXED);
            break;
        }

        HostGemmCtx g_gu = { c->fmt_tag, c->cdsp_fmt, c->bits, c->gb, c->pb, c->tst, hm, gu_rows, c->h_dim, ct_h,
                             gu_w, NULL, sub_xs, sub_bs, sub_xq, gu_y };
        if (hm == 1) {
            /* The quantized input is immutable until all workers join. */
            size_t tile = (size_t)c->hit_m[h0] * ct_h;
            g_gu.xq_all = c->xq_in + tile * 64u;
            g_gu.xs_all = c->xs_in + tile;
            g_gu.bias_all = c->bias_in + tile;
        } else {
            for (uint32_t k = 0; k < hm; k++) {
                uint32_t m = c->hit_m[h0 + k];
                memcpy(sub_xq + (size_t)k * c->h_dim, c->xq_in + (size_t)m * c->h_dim, c->h_dim);
                memcpy(sub_xs + (size_t)k * ct_h, c->xs_in + (size_t)m * ct_h, (size_t)ct_h * sizeof(float));
                memcpy(sub_bs + (size_t)k * ct_h, c->bias_in + (size_t)m * ct_h, (size_t)ct_h * sizeof(float));
            }
        }
        host_gemm_par(&g_gu, 0u, 1u);
        for (uint32_t k = 0; k < hm; k++) {
            const float *gy = gu_y + (size_t)k * gu_rows;
            float *mf = mid_f + (size_t)k * c->ei;
            for (uint32_t i = 0; i < c->ei; i++) {
                float g = gy[i]; mf[i] = (g / (1.f + expf(-g))) * gy[c->ei + i];
            }
        }
        quant_act_tiles(mid_f, hm, c->ei, c->do_fwht, c->offset, mid_xq, mid_xs, mid_bs, gu_y);
        HostGemmCtx g_dn = { c->fmt_tag, c->cdsp_fmt, c->bits, c->gb, c->pb, c->tst, hm, c->h_dim, c->ei, ct_ei,
                             dn_w, NULL, mid_xs, mid_bs, mid_xq, c->hit_dn_out + (size_t)h0 * c->h_dim };
        host_gemm_par(&g_dn, 0u, 1u);
        if (slot) moe_cache_release(slot, 1);
    }
    free(gu_tmp); free(dn_tmp); free(heap);
}

#ifdef LINFER_HAS_IO_URING
enum { MOE_URING_BATCH = 16, MOE_URING_QD = 32 };
typedef struct {
    int fd, init;
    uint32_t sq_mask, cq_mask;
    uint32_t *sq_head, *sq_tail, *sq_array;
    uint32_t *cq_head, *cq_tail;
    struct io_uring_sqe *sqes;
    struct io_uring_cqe *cqes;
} LinferUring;
static pthread_mutex_t g_uring_mu = PTHREAD_MUTEX_INITIALIZER;
static LinferUring g_uring = { .fd = -1, .init = 0 };

static int linfer_uring_ensure(void) {
    if (g_uring.init) return g_uring.fd >= 0 ? 0 : -1;
    g_uring.init = 1;
    const char *env = getenv("LINFER_IO_URING");
    if (env && !strcmp(env, "0")) return -1;
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    long fd = syscall(__NR_io_uring_setup, MOE_URING_QD, &p);
    if (fd < 0) return -1;
    size_t sq_sz = (size_t)p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
    size_t cq_sz = (size_t)p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    if ((p.features & IORING_FEAT_SINGLE_MMAP) && cq_sz > sq_sz) sq_sz = cq_sz;
    uint8_t *sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, (int)fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) { close((int)fd); return -1; }
    uint8_t *cq_ptr = (p.features & IORING_FEAT_SINGLE_MMAP)
        ? sq_ptr
        : mmap(NULL, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, (int)fd, IORING_OFF_CQ_RING);
    if (cq_ptr == MAP_FAILED) { munmap(sq_ptr, sq_sz); close((int)fd); return -1; }
    struct io_uring_sqe *sqes = mmap(NULL, (size_t)p.sq_entries * sizeof(*sqes),
                                     PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, (int)fd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cq_sz);
        munmap(sq_ptr, sq_sz);
        close((int)fd);
        return -1;
    }
    g_uring.fd = (int)fd;
    g_uring.sq_head = (uint32_t *)(sq_ptr + p.sq_off.head);
    g_uring.sq_tail = (uint32_t *)(sq_ptr + p.sq_off.tail);
    g_uring.sq_mask = *(uint32_t *)(sq_ptr + p.sq_off.ring_mask);
    g_uring.sq_array = (uint32_t *)(sq_ptr + p.sq_off.array);
    g_uring.cq_head = (uint32_t *)(cq_ptr + p.cq_off.head);
    g_uring.cq_tail = (uint32_t *)(cq_ptr + p.cq_off.tail);
    g_uring.cq_mask = *(uint32_t *)(cq_ptr + p.cq_off.ring_mask);
    g_uring.cqes = (struct io_uring_cqe *)(cq_ptr + p.cq_off.cqes);
    g_uring.sqes = sqes;
    return 0;
}

typedef struct {
    MoeRoutedCtx *c;
    uint32_t count, next_idx;
    uint32_t ai[MOE_URING_BATCH];
    const uint8_t *gu_w[MOE_URING_BATCH], *dn_w[MOE_URING_BATCH];
} MoeUringComputeCtx;

static void moe_uring_compute_par(const void *vctx, uint32_t tid, uint32_t nth) {
    (void)tid; (void)nth;
    MoeUringComputeCtx *u = (MoeUringComputeCtx *)vctx;
    MoeRoutedCtx *c = u->c;
    uint32_t gu_rows = 2u * c->ei, ct_h = c->h_dim >> 6, ct_ei = c->ei >> 6;
    uint32_t max_hm = 0u;
    for (uint32_t k = 0u; k < u->count; ++k) {
        uint32_t eid = c->active_eids[u->ai[k]];
        uint32_t hm = c->hit_off[eid + 1u] - c->hit_off[eid];
        if (hm > max_hm) max_hm = hm;
    }
    if (!max_hm) return;
    MoeLocalScratch local;
    float *gu_y = local.f;
    int8_t *mid_xq = local.q;
    void *heap = NULL;
    size_t gather = max_hm > 1u ? max_hm : 0u;
    if (gather || c->ei > MOE_LOCAL_EI) {
        uint64_t nf = (uint64_t)max_hm * (3u * c->ei + 2u * ct_ei) + (uint64_t)gather * 2u * ct_h;
        uint64_t nq = (uint64_t)max_hm * c->ei + (uint64_t)gather * c->h_dim;
        if (nq > PTRDIFF_MAX || nf > (PTRDIFF_MAX - nq) / sizeof(float)) {
            __atomic_store_n(&c->err_rc, EOVERFLOW, __ATOMIC_RELAXED);
            return;
        }
        heap = malloc((size_t)(nf * sizeof(float) + nq));
        if (!heap) { __atomic_store_n(&c->err_rc, ENOMEM, __ATOMIC_RELAXED); return; }
        gu_y = (float *)heap;
        mid_xq = (int8_t *)(gu_y + nf);
    }
    float *mid_f = gu_y + (size_t)max_hm * gu_rows;
    float *mid_xs = mid_f + (size_t)max_hm * c->ei;
    float *mid_bs = mid_xs + (size_t)max_hm * ct_ei;
    float *sub_xs = mid_bs + (size_t)max_hm * ct_ei;
    float *sub_bs = sub_xs + gather * ct_h;
    int8_t *sub_xq = mid_xq + (size_t)max_hm * c->ei;
    for (;;) {
        uint32_t k = __atomic_fetch_add(&u->next_idx, 1u, __ATOMIC_RELAXED);
        if (k >= u->count || __atomic_load_n(&c->err_rc, __ATOMIC_RELAXED) != 0) break;
        uint32_t eid = c->active_eids[u->ai[k]];
        uint32_t h0 = c->hit_off[eid], hm = c->hit_off[eid + 1u] - h0;
        HostGemmCtx g_gu = { c->fmt_tag, c->cdsp_fmt, c->bits, c->gb, c->pb, c->tst, hm, gu_rows, c->h_dim, ct_h,
                             u->gu_w[k], NULL, sub_xs, sub_bs, sub_xq, gu_y };
        if (hm == 1u) {
            size_t tile = (size_t)c->hit_m[h0] * ct_h;
            g_gu.xq_all = c->xq_in + tile * 64u;
            g_gu.xs_all = c->xs_in + tile;
            g_gu.bias_all = c->bias_in + tile;
        } else {
            for (uint32_t j = 0u; j < hm; ++j) {
                uint32_t m = c->hit_m[h0 + j];
                memcpy(sub_xq + (size_t)j * c->h_dim, c->xq_in + (size_t)m * c->h_dim, c->h_dim);
                memcpy(sub_xs + (size_t)j * ct_h, c->xs_in + (size_t)m * ct_h, (size_t)ct_h * sizeof(float));
                memcpy(sub_bs + (size_t)j * ct_h, c->bias_in + (size_t)m * ct_h, (size_t)ct_h * sizeof(float));
            }
        }
        host_gemm_par(&g_gu, 0u, 1u);
        for (uint32_t j = 0u; j < hm; ++j) {
            const float *gy = gu_y + (size_t)j * gu_rows;
            float *mf = mid_f + (size_t)j * c->ei;
            for (uint32_t i = 0u; i < c->ei; ++i) {
                float g = gy[i]; mf[i] = (g / (1.f + expf(-g))) * gy[c->ei + i];
            }
        }
        quant_act_tiles(mid_f, hm, c->ei, c->do_fwht, c->offset, mid_xq, mid_xs, mid_bs, gu_y);
        HostGemmCtx g_dn = { c->fmt_tag, c->cdsp_fmt, c->bits, c->gb, c->pb, c->tst, hm, c->h_dim, c->ei, ct_ei,
                             u->dn_w[k], NULL, mid_xs, mid_bs, mid_xq, c->hit_dn_out + (size_t)h0 * c->h_dim };
        host_gemm_par(&g_dn, 0u, 1u);
    }
    free(heap);
}

static int moe_routed_iouring(MoeRoutedCtx *c) {
    pthread_mutex_lock(&g_uring_mu);
    if (linfer_uring_ensure() != 0) {
        pthread_mutex_unlock(&g_uring_mu);
        return -1; /* caller falls back to par_run_ext(moe_routed_par) */
    }
    int rc = 0;
    uint32_t max_len = 4u << 20;
    for (uint32_t w0 = 0u; w0 < c->num_active && !rc; w0 += MOE_URING_BATCH) {
        uint32_t cnt = (c->num_active - w0 < MOE_URING_BATCH) ? (c->num_active - w0) : MOE_URING_BATCH;
        ExpertSlot *slots[MOE_URING_BATCH];
        uint8_t *gu_tmp[MOE_URING_BATCH], *dn_tmp[MOE_URING_BATCH];
        uint8_t *gu_w[MOE_URING_BATCH], *dn_w[MOE_URING_BATCH];
        uint8_t is_hit[MOE_URING_BATCH], need_fb_gu[MOE_URING_BATCH], need_fb_dn[MOE_URING_BATCH];
        memset(slots, 0, sizeof(slots));
        memset(gu_tmp, 0, sizeof(gu_tmp));
        memset(dn_tmp, 0, sizeof(dn_tmp));
        memset(is_hit, 0, sizeof(is_hit));
        memset(need_fb_gu, 0, sizeof(need_fb_gu));
        memset(need_fb_dn, 0, sizeof(need_fb_dn));

        uint32_t sq_tail = *g_uring.sq_tail;
        uint32_t submitted = 0u;
        MoeUringComputeCtx hits_ctx = { .c = c, .count = 0u, .next_idx = 0u };
        MoeUringComputeCtx miss_ctx = { .c = c, .count = 0u, .next_idx = 0u };

        for (uint32_t k = 0u; k < cnt && !rc; ++k) {
            uint32_t ai = w0 + k, eid = c->active_eids[ai];
            uint64_t gu = c->gu_off + (uint64_t)eid * c->gu_one;
            uint64_t dn = c->dn_off + (uint64_t)eid * c->dn_one;
            int hit = 0;
            slots[k] = moe_cache_claim(c, gu, dn, &hit);
            is_hit[k] = (uint8_t)hit;
            if (slots[k]) {
                ExpertCache *a = c->b_gu->cache;
                gu_w[k] = (uint8_t *)a + a->payload + (size_t)(slots[k] - a->slots) * a->stride;
                dn_w[k] = gu_w[k] + a->dn_start;
            } else {
                if (c->b_gu->paged) gu_tmp[k] = moe_weight_scratch((size_t)c->gu_one);
                if (c->b_dn->paged) dn_tmp[k] = moe_weight_scratch((size_t)c->dn_one);
                gu_w[k] = c->b_gu->paged ? gu_tmp[k] : (c->b_gu->ptr + gu);
                dn_w[k] = c->b_dn->paged ? dn_tmp[k] : (c->b_dn->ptr + dn);
            }
            if (!gu_w[k] || !dn_w[k]) { rc = ENOMEM; break; }
            if (hit) {
                uint32_t idx = hits_ctx.count++;
                hits_ctx.ai[idx] = ai; hits_ctx.gu_w[idx] = gu_w[k]; hits_ctx.dn_w[idx] = dn_w[k];
                continue;
            }
            uint32_t midx = miss_ctx.count++;
            miss_ctx.ai[midx] = ai; miss_ctx.gu_w[midx] = gu_w[k]; miss_ctx.dn_w[midx] = dn_w[k];
            if (c->b_gu->paged) {
                uint64_t pos = c->b_gu->file_off + gu;
                if (c->gu_one <= max_len && ((pos | (uintptr_t)gu_w[k] | c->gu_one) % LINFER_PAGE) == 0u) {
                    uint32_t sqi = sq_tail & g_uring.sq_mask;
                    struct io_uring_sqe *sqe = &g_uring.sqes[sqi];
                    memset(sqe, 0, sizeof(*sqe));
                    sqe->opcode = IORING_OP_READ;
                    sqe->fd = c->b_gu->fd;
                    sqe->off = pos;
                    sqe->addr = (uint64_t)(uintptr_t)gu_w[k];
                    sqe->len = (uint32_t)c->gu_one;
                    sqe->user_data = ((uint64_t)k << 1) | 0u;
                    g_uring.sq_array[sqi] = sqi;
                    sq_tail++; submitted++;
                } else need_fb_gu[k] = 1u;
            }
            if (c->b_dn->paged) {
                uint64_t pos = c->b_dn->file_off + dn;
                if (c->dn_one <= max_len && ((pos | (uintptr_t)dn_w[k] | c->dn_one) % LINFER_PAGE) == 0u) {
                    uint32_t sqi = sq_tail & g_uring.sq_mask;
                    struct io_uring_sqe *sqe = &g_uring.sqes[sqi];
                    memset(sqe, 0, sizeof(*sqe));
                    sqe->opcode = IORING_OP_READ;
                    sqe->fd = c->b_dn->fd;
                    sqe->off = pos;
                    sqe->addr = (uint64_t)(uintptr_t)dn_w[k];
                    sqe->len = (uint32_t)c->dn_one;
                    sqe->user_data = ((uint64_t)k << 1) | 1u;
                    g_uring.sq_array[sqi] = sqi;
                    sq_tail++; submitted++;
                } else need_fb_dn[k] = 1u;
            }
        }
        /* Submit all miss reads in ONE syscall so UFS 4.0 sees full queue depth immediately */
        if (submitted > 0u) {
            __atomic_store_n(g_uring.sq_tail, sq_tail, __ATOMIC_RELEASE);
            long sret;
            do {
                sret = syscall(__NR_io_uring_enter, g_uring.fd, submitted, 0, 0, NULL, 0);
            } while (sret < 0 && errno == EINTR);
            if (sret < 0) rc = errno;
        }
        /* Overlap: compute all cache hits while UFS 4.0 serves the misses in flight! */
        if (!rc && hits_ctx.count > 0u) {
            par_run_ext(hits_ctx.count, 0, moe_uring_compute_par, &hits_ctx);
            if (c->err_rc) rc = c->err_rc;
        }
        /* Reap all submitted UFS reads */
        uint32_t reaped = 0u;
        while (reaped < submitted) {
            uint32_t cq_head = *g_uring.cq_head;
            uint32_t cq_tail = __atomic_load_n(g_uring.cq_tail, __ATOMIC_ACQUIRE);
            if (cq_head == cq_tail) {
                long eret = syscall(__NR_io_uring_enter, g_uring.fd, 0, 1, IORING_ENTER_GETEVENTS, NULL, 0);
                if (eret < 0 && errno == EINTR) continue;
                if (eret < 0) { rc = errno; break; }
                continue;
            }
            while (cq_head != cq_tail && reaped < submitted) {
                struct io_uring_cqe *cqe = &g_uring.cqes[cq_head & g_uring.cq_mask];
                uint32_t k = (uint32_t)(cqe->user_data >> 1);
                uint32_t is_dn = (uint32_t)(cqe->user_data & 1u);
                int32_t res = cqe->res;
                uint64_t want = is_dn ? c->dn_one : c->gu_one;
                if (res < 0) { if (!rc) rc = -res; }
                else if ((uint64_t)res != want) {
                    if (is_dn) need_fb_dn[k] = 1u; else need_fb_gu[k] = 1u;
                }
                cq_head++; reaped++;
            }
            __atomic_store_n(g_uring.cq_head, cq_head, __ATOMIC_RELEASE);
        }
        /* Complete any unaligned or short reads via pread fallback */
        for (uint32_t k = 0u; k < cnt && !rc; ++k) {
            uint32_t eid = c->active_eids[w0 + k];
            if (need_fb_gu[k]) rc = moe_read_expert(c->b_gu, c->gu_off + (uint64_t)eid * c->gu_one, gu_w[k], (size_t)c->gu_one);
            if (!rc && need_fb_dn[k]) rc = moe_read_expert(c->b_dn, c->dn_off + (uint64_t)eid * c->dn_one, dn_w[k], (size_t)c->dn_one);
        }
        /* Compute all newly loaded misses in parallel across all cores */
        if (!rc && miss_ctx.count > 0u) {
            par_run_ext(miss_ctx.count, 0, moe_uring_compute_par, &miss_ctx);
            if (c->err_rc) rc = c->err_rc;
        }
        for (uint32_t k = 0u; k < cnt; ++k) {
            if (slots[k]) moe_cache_release(slots[k], rc == 0 || is_hit[k]);
            free(gu_tmp[k]);
            free(dn_tmp[k]);
        }
    }
    pthread_mutex_unlock(&g_uring_mu);
    c->err_rc = rc;
    return 0;
}
#endif

/* Qwen4 routed experts. One serialized 12 MiB staging area per live FastRPC
   session batches up to 8 active expert pairs per Method 2 cmd=3 invoke while
   retaining the 4 MiB per-pair ceiling (3,244,032 bytes for HQ8 at 2048x512). */
enum { MOE_RPC_BYTES = 12 << 20, MOE_RPC_SINGLE = 4 << 20, MOE_RPC_DIM = 4096,
       MOE_RPC_BATCH = 8, MOE_RPC_DESC_BYTES = MOE_RPC_BATCH * (int)sizeof(MoePairDesc) };
typedef struct {
    uint64_t handle, submitted[2], completed[2], pairs, hits, staged_bytes;
    uint8_t *base;
    void *io;
    int failed;
} MoeRpc;
static pthread_mutex_t moe_rpc_mu = PTHREAD_MUTEX_INITIALIZER;
static MoeRpc moe_rpc;

/* Called under moe_rpc_mu. Never acquire it from inside rpc_mu. */
static void moe_rpc_drop(void) {
    MoeRpc *s = &moe_rpc;
    if (!s->handle) return;
    fprintf(stderr, "[cdsp-experts] gu_submitted=%llu gu_completed=%llu dn_submitted=%llu "
            "dn_completed=%llu pairs=%llu token_hits=%llu staged_bytes=%llu error=%d\n",
            (unsigned long long)s->submitted[0], (unsigned long long)s->completed[0],
            (unsigned long long)s->submitted[1], (unsigned long long)s->completed[1],
            (unsigned long long)s->pairs, (unsigned long long)s->hits,
            (unsigned long long)s->staged_bytes, s->failed);
    if (s->base) { native_unmap_bank(s->base); g_rpcmem_free(s->base); }
    free(s->io);
    *s = (MoeRpc){0};
}

typedef struct {
    const MoeRoutedCtx *c;
    uint8_t *io0;
    uint32_t w0, cnt, next_k;
    ExpertSlot *slots[MOE_RPC_BATCH];
    void *tmp[MOE_RPC_BATCH];
    const uint8_t *gu_src[MOE_RPC_BATCH], *dn_src[MOE_RPC_BATCH];
    int rc[MOE_RPC_BATCH];
} MoePrefetchCtx;

static void moe_rpc_prefetch_par(const void *vctx, uint32_t tid, uint32_t nth) {
    (void)tid; (void)nth;
    MoePrefetchCtx *p = (MoePrefetchCtx *)vctx;
    const MoeRoutedCtx *c = p->c;
    for (;;) {
        uint32_t k = __atomic_fetch_add(&p->next_k, 1u, __ATOMIC_RELAXED);
        if (k >= p->cnt) break;
        uint32_t eid = c->active_eids[p->w0 + k];
        uint64_t gu = c->gu_off + (uint64_t)eid * c->gu_one;
        uint64_t dn = c->dn_off + (uint64_t)eid * c->dn_one;
        if (gu > c->b_gu->byte_len || c->gu_one > c->b_gu->byte_len - gu ||
            dn > c->b_dn->byte_len || c->dn_one > c->b_dn->byte_len - dn) {
            p->rc[k] = EINVAL;
            continue;
        }
        int hit = 0, rc = 0;
        ExpertSlot *slot = moe_cache_claim(c, gu, dn, &hit);
        uint8_t *gu_w = NULL, *dn_w = NULL;
        if (slot) {
            ExpertCache *a = c->b_gu->cache;
            gu_w = (uint8_t *)a + a->payload + (size_t)(slot - a->slots) * a->stride;
            dn_w = gu_w + a->dn_start;
        } else {
            uint8_t *buf = NULL;
            if (c->b_gu->paged || c->b_dn->paged) {
                if (k == 0u && p->io0) buf = p->io0;
                else {
                    rc = posix_memalign(&p->tmp[k], LINFER_PAGE, (size_t)(c->gu_one + c->dn_one));
                    if (!rc) buf = (uint8_t *)p->tmp[k];
                }
            }
            if (!rc) {
                gu_w = c->b_gu->paged ? buf : (c->b_gu->ptr + gu);
                dn_w = c->b_dn->paged ? (buf + c->gu_one) : (c->b_dn->ptr + dn);
            }
        }
        if (!rc && !hit && c->b_gu->paged) rc = moe_read_expert(c->b_gu, gu, gu_w, (size_t)c->gu_one);
        if (!rc && !hit && c->b_dn->paged) rc = moe_read_expert(c->b_dn, dn, dn_w, (size_t)c->dn_one);
        if (rc && slot) {
            moe_cache_release(slot, 0);
            slot = NULL;
        }
        p->slots[k] = slot;
        p->gu_src[k] = gu_w;
        p->dn_src[k] = dn_w;
        p->rc[k] = rc;
    }
}

static int rpc_moe_batch(const MoeRoutedCtx *c, uint8_t *weights, uint32_t aligned_bytes,
                         const MoePairDesc *descs, const uint32_t *out_pos,
                         uint32_t n_desc, uint32_t tot_y, const float *input,
                         const uint32_t *x_tok_idx, uint32_t x_rows) {
    MoeRpc *s = &moe_rpc;
    if (!n_desc || n_desc > MOE_RPC_BATCH || !tot_y || tot_y > MOE_RPC_BATCH ||
        aligned_bytes > BR_LIMIT - BR_EXTRA) return -EINVAL;
    uint8_t *base = weights - BR_CTRL;
    DoorbellState *db = (DoorbellState *)base;
    s->submitted[0] += n_desc;
    s->submitted[1] += n_desc;
    pthread_mutex_lock(&rpc_mu);
    uint32_t h = c->h_dim;
    float *x_win = (float *)(weights + aligned_bytes + MOE_RPC_DESC_BYTES);
    for (uint32_t j = 0; j < x_rows; ++j)
        memcpy(x_win + (size_t)j * h, input + (size_t)x_tok_idx[j] * h, h * sizeof(float));
    uint32_t seq = db->done_seq + 1u;
    db->magic = 0x4C494E46u;
    db->cmd = 3u;
    db->pad[0] = n_desc;
    db->pad[1] = tot_y;
    db->fmt = c->cdsp_fmt;
    db->rows = c->h_dim;
    db->cols = c->ei;
    db->had_block = c->do_fwht ? 64u : 0u;
    db->w_off = aligned_bytes;
    db->x_off = aligned_bytes + MOE_RPC_DESC_BYTES;
    db->y_off = aligned_bytes + BR_VECTOR;
    memcpy(weights + aligned_bytes, descs, (size_t)n_desc * sizeof(MoePairDesc));
    __atomic_store_n(&db->seq, seq, __ATOMIC_RELEASE);
    int rc = -EINVAL;
#if defined(__GLIBC__) && defined(__linux__)
    if (bridge_path) {
        for (unsigned i = 0; i < BR_SLOTS; ++i) {
            if (maps[i] != base || s->handle != bridge_handle) continue;
            BridgeMsg m = {.op = BR_STEP, .slot = i};
            rc = exchange(&m, NULL);
            break;
        }
    } else
#endif
    rc = native_step_bank_locked(s->handle, base, aligned_bytes + BR_EXTRA);
    if (!rc && __atomic_load_n(&db->done_seq, __ATOMIC_ACQUIRE) != seq) rc = -EIO;
    if (!rc) rc = (int)db->rc;
    if (!rc) {
        const float *y_src = (const float *)(weights + aligned_bytes + BR_VECTOR);
        for (uint32_t d = 0; d < n_desc; ++d) {
            memcpy(c->hit_dn_out + (size_t)out_pos[d] * c->h_dim,
                   y_src + (size_t)descs[d].y_row * c->h_dim,
                   (size_t)descs[d].mb * c->h_dim * sizeof(float));
        }
    }
    pthread_mutex_unlock(&rpc_mu);
    if (!rc) {
        s->completed[0] += n_desc;
        s->completed[1] += n_desc;
        s->hits += tot_y;
    }
    return rc;
}

static int moe_routed_cdsp(uint64_t handle, const MoeRoutedCtx *c, const float *input) {
    if (!handle || c->ei > MOE_RPC_DIM || c->h_dim > MOE_RPC_DIM ||
        c->gu_one > MOE_RPC_SINGLE || c->dn_one > MOE_RPC_SINGLE - c->gu_one) return EINVAL;
    if (cdsp_bind() || !g_rpcmem_alloc || !g_rpcmem_free || !g_invoke) return ENODEV;
    pthread_mutex_lock(&moe_rpc_mu);
    MoeRpc *s = &moe_rpc;
    if (s->handle && s->handle != handle) {
        pthread_mutex_unlock(&moe_rpc_mu);
        return EBUSY;
    }
    if (!s->handle) s->handle = handle;
    int direct = (c->b_gu == c->b_dn) && c->b_gu->is_rpcmem;
    if (!s->failed && c->num_active > 0u) {
        if (direct) {
            if (c->b_gu->byte_len > BR_LIMIT - BR_EXTRA || c->b_gu->paged) s->failed = EINVAL;
        } else {
            if (!s->base) {
                s->base = g_rpcmem_alloc(25, 1, MOE_RPC_BYTES + BR_EXTRA);
                if (!s->base) s->failed = ENOMEM;
                else memset(s->base, 0, BR_CTRL);
            }
            if (!s->failed && (c->b_gu->paged || c->b_dn->paged) && !c->b_gu->cache && !s->io)
                s->failed = posix_memalign(&s->io, LINFER_PAGE, MOE_RPC_SINGLE);
        }
    }
    uint32_t pair_bytes = (uint32_t)(c->gu_one + c->dn_one);
    uint8_t *weights = direct ? c->b_gu->ptr : (s->base ? s->base + BR_CTRL : NULL);
    uint32_t aligned_bytes = direct ? (uint32_t)((c->b_gu->byte_len + 4095u) & ~4095ULL) : MOE_RPC_BYTES;
    for (uint32_t w0 = 0; !s->failed && w0 < c->num_active; w0 += MOE_RPC_BATCH) {
        uint32_t cnt = (c->num_active - w0 < MOE_RPC_BATCH) ? (c->num_active - w0) : MOE_RPC_BATCH;
        MoePrefetchCtx p = { .c = c, .io0 = (uint8_t *)s->io, .w0 = w0, .cnt = cnt, .next_k = 0u };
        if (!direct) par_run_ext(cnt, (c->b_gu->paged || c->b_dn->paged), moe_rpc_prefetch_par, &p);
        MoePairDesc descs[MOE_RPC_BATCH];
        uint32_t out_pos[MOE_RPC_BATCH];
        uint32_t n_desc = 0u, x_rows = 0u, y_rows = 0u, staged_used = 0u, rel_begin = 0u;
        int shared_m = -1, shared_xr = 0, rc = 0;
        uint32_t x_tok_idx[MOE_RPC_BATCH];
        for (uint32_t k = 0; !rc && k < cnt; ++k) {
            uint32_t eid = c->active_eids[w0 + k];
            uint32_t h0 = c->hit_off[eid], end = c->hit_off[eid + 1u], hm = end - h0;
            uint32_t first_mb = hm < MOE_RPC_BATCH ? hm : MOE_RPC_BATCH;
            if (!direct && p.rc[k]) {
                if (n_desc > 0u) {
                    rc = rpc_moe_batch(c, weights, aligned_bytes, descs, out_pos, n_desc, y_rows, input, x_tok_idx, x_rows);
                    if (!rc) {
                        for (uint32_t j = rel_begin; j < k; ++j)
                            if (p.slots[j]) { moe_cache_release(p.slots[j], 1); p.slots[j] = NULL; }
                        s->pairs += (k - rel_begin);
                        rel_begin = k;
                    }
                    n_desc = 0u;
                }
                if (!rc) rc = p.rc[k];
                break;
            }
            if (n_desc > 0u && (n_desc == MOE_RPC_BATCH || y_rows + first_mb > MOE_RPC_BATCH ||
                                (!direct && staged_used + pair_bytes > MOE_RPC_BYTES))) {
                rc = rpc_moe_batch(c, weights, aligned_bytes, descs, out_pos, n_desc, y_rows, input, x_tok_idx, x_rows);
                if (rc) break;
                for (uint32_t j = rel_begin; j < k; ++j)
                    if (p.slots[j]) { moe_cache_release(p.slots[j], 1); p.slots[j] = NULL; }
                s->pairs += (k - rel_begin);
                rel_begin = k;
                n_desc = x_rows = y_rows = staged_used = 0u;
                shared_m = -1;
            }
            uint32_t gu_w_off, dn_w_off;
            if (direct) {
                uint64_t gu = c->gu_off + (uint64_t)eid * c->gu_one;
                uint64_t dn = c->dn_off + (uint64_t)eid * c->dn_one;
                if (gu > c->b_gu->byte_len || c->gu_one > c->b_gu->byte_len - gu ||
                    dn > c->b_dn->byte_len || c->dn_one > c->b_dn->byte_len - dn) { rc = EINVAL; break; }
                gu_w_off = (uint32_t)gu;
                dn_w_off = (uint32_t)dn;
            } else {
                memcpy(weights + staged_used, p.gu_src[k], (size_t)c->gu_one);
                memcpy(weights + staged_used + c->gu_one, p.dn_src[k], (size_t)c->dn_one);
                gu_w_off = staged_used;
                dn_w_off = staged_used + (uint32_t)c->gu_one;
                staged_used += pair_bytes;
                s->staged_bytes += pair_bytes;
            }
            for (uint32_t start = h0; start < end; ) {
                uint32_t mb = (end - start < MOE_RPC_BATCH) ? (end - start) : MOE_RPC_BATCH;
                if (n_desc > 0u && (n_desc == MOE_RPC_BATCH || y_rows + mb > MOE_RPC_BATCH)) {
                    rc = rpc_moe_batch(c, weights, aligned_bytes, descs, out_pos, n_desc, y_rows, input, x_tok_idx, x_rows);
                    if (rc) break;
                    for (uint32_t j = rel_begin; j < k; ++j)
                        if (p.slots[j]) { moe_cache_release(p.slots[j], 1); p.slots[j] = NULL; }
                    s->pairs += (k - rel_begin);
                    rel_begin = k;
                    n_desc = x_rows = y_rows = 0u;
                    staged_used = direct ? 0u : pair_bytes;
                    shared_m = -1;
                }
                uint32_t xr;
                if (mb == 1u && (int)c->hit_m[start] == shared_m) {
                    xr = (uint32_t)shared_xr;
                } else {
                    xr = x_rows;
                    for (uint32_t j = 0; j < mb; ++j)
                        x_tok_idx[xr + j] = c->hit_m[start + j];
                    if (mb == 1u && shared_m < 0) { shared_m = (int)c->hit_m[start]; shared_xr = (int)xr; }
                    x_rows += mb;
                }
                descs[n_desc] = (MoePairDesc){ gu_w_off, dn_w_off, (uint16_t)xr, (uint16_t)y_rows, (uint16_t)mb, 0u };
                out_pos[n_desc] = start;
                n_desc++;
                y_rows += mb;
                start += mb;
            }
        }
        if (!rc && n_desc > 0u) {
            rc = rpc_moe_batch(c, weights, aligned_bytes, descs, out_pos, n_desc, y_rows, input, x_tok_idx, x_rows);
            if (!rc) {
                for (uint32_t j = rel_begin; j < cnt; ++j)
                    if (p.slots[j]) { moe_cache_release(p.slots[j], 1); p.slots[j] = NULL; }
                s->pairs += (cnt - rel_begin);
            }
        }
        for (uint32_t j = 0; j < cnt; ++j) {
            if (p.slots[j]) moe_cache_release(p.slots[j], 0);
            free(p.tmp[j]);
        }
        if (rc) s->failed = rc;
    }
    int rc = s->failed;
    pthread_mutex_unlock(&moe_rpc_mu);
    return rc;
}

LEAN_EXPORT lean_obj_res linfer_cdsp_close(uint64_t h64) {
    if (cdsp_bind() != 0) return cdsp_miss();
    pthread_mutex_lock(&moe_rpc_mu);
#if defined(__GLIBC__) && defined(__linux__)
    /* Preserve the sticky error and counters if the caller still owns a
       mapped bank. Session close must be serialized with bank opens. */
    if (g_close == bridge_close && moe_rpc.handle == h64 && h64) {
        int busy = 0;
        pthread_mutex_lock(&rpc_mu);
        for (unsigned i = 0; i < BR_SLOTS; ++i)
            if (maps[i] && maps[i] != moe_rpc.base) busy = 1;
        pthread_mutex_unlock(&rpc_mu);
        if (busy) {
            pthread_mutex_unlock(&moe_rpc_mu);
            return cdsp_rc(-EBUSY);
        }
    }
#endif
    if (!bridge_path && h64) {
        int busy = 0;
        pthread_mutex_lock(&rpc_mu);
        for (unsigned i = 0; i < BR_SLOTS; ++i)
            if (native_maps[i].base && native_maps[i].handle == h64 && native_maps[i].base != moe_rpc.base) busy = 1;
        pthread_mutex_unlock(&rpc_mu);
        if (busy) {
            pthread_mutex_unlock(&moe_rpc_mu);
            return cdsp_rc(-EBUSY);
        }
    }
    if (moe_rpc.handle == h64) moe_rpc_drop();
    int rc = g_close(h64);
    pthread_mutex_unlock(&moe_rpc_mu);
    if (rc) return cdsp_rc(rc);
    return lean_io_result_mk_ok(lean_box(0));
}

#ifdef LINFER_ENABLE_CUDA
#include "../cuda/moe.h"
#endif

/* Host and CUDA experts share quantized inputs. The CDSP reads the floats. */
static int moe_acts_make(const LinferMoeDesc *d, MoeRoutedCtx *c, QuantActs *q) {
    LinferGemmDesc g = { .x_in = d->x_in, .m_tokens = d->m_tokens, .cols = c->h_dim,
                         .had_block = c->do_fwht, .offset = c->offset };
    int rc = quant_acts_make(&g, q);
    if (!rc) { c->xq_in = q->xq; c->xs_in = q->xs; c->bias_in = q->bias; }
    return rc;
}

static int linfer_cdsp_moe(const LinferMoeDesc *d, int *rc) {
    if (!d->cdsp_h64 || d->fmt_tag > 3u || (d->paged && d->m_tokens < cdsp_m_threshold())) return 0;
    *rc = moe_routed_cdsp(d->cdsp_h64, (const MoeRoutedCtx *)d->ctx, d->x_in);
    return 1;
}

#ifdef LINFER_ENABLE_CUDA
static int linfer_cuda_moe(const LinferMoeDesc *d, int *rc) {
    if (!d->use_cuda) return 0;
    MoeRoutedCtx *c = (MoeRoutedCtx *)d->ctx;
    QuantActs q = {0};
    if ((*rc = moe_acts_make(d, c, &q))) return 1;
    *rc = moe_routed_cuda(c, d->gu_bank_id, d->dn_bank_id, d->num_experts, d->m_tokens, d->hits);
    quant_acts_free(&q);
    return 1;
}
#endif

static int linfer_cpu_moe(const LinferMoeDesc *d, int *rc) {
    MoeRoutedCtx *c = (MoeRoutedCtx *)d->ctx;
    QuantActs q = {0};
    if ((*rc = moe_acts_make(d, c, &q))) return 1;
    int done = 0;
#ifdef LINFER_HAS_IO_URING
    done = d->paged && c->num_active >= 2u && moe_routed_iouring(c) == 0;
#endif
    if (!done) par_run_ext(c->num_active, d->paged, moe_routed_par, c);
    *rc = c->err_rc;
    quant_acts_free(&q);
    return 1;
}

LEAN_EXPORT lean_obj_res linfer_moe_routed(uint64_t gu_bank_id, uint64_t gu_off, uint64_t dn_bank_id, uint64_t dn_off, uint32_t fmt_tag, uint32_t had_block, uint32_t m_tok, uint32_t h_dim, uint32_t num_exp, uint32_t top_k, uint32_t ei, b_lean_obj_arg x_obj, b_lean_obj_arg rlog_obj, b_lean_obj_arg sh_out_obj, b_lean_obj_arg sh_gate_obj, uint64_t expert_cdsp) {
    if (!lean_is_sarray(x_obj) || !lean_is_sarray(rlog_obj) || !lean_is_sarray(sh_out_obj) || !lean_is_sarray(sh_gate_obj))
        return linfer_err("moe_routed arg is not ByteArray", EINVAL);
    if ((fmt_tag > 3u && fmt_tag != 7u) || !m_tok || m_tok > 4096u || h_dim < 64u || h_dim > 16384u || (h_dim & 63u) ||
        !num_exp || num_exp > 1024u || !top_k || top_k > num_exp || top_k > 32u ||
        ei < 64u || ei > 16384u || (ei & 63u))
        return linfer_err("moe_routed shape rejected", EINVAL);
    if (lean_sarray_size(x_obj) != (uint64_t)m_tok * h_dim * 4ULL ||
        lean_sarray_size(rlog_obj) != (uint64_t)m_tok * num_exp * 4ULL ||
        lean_sarray_size(sh_out_obj) != (uint64_t)m_tok * h_dim * 4ULL ||
        lean_sarray_size(sh_gate_obj) != (uint64_t)m_tok * 4ULL)
        return linfer_err("moe_routed byte size mismatch", EINVAL);
    const char *opt = getenv("LINFER_CUDA_EXPERTS");
    int use_cuda = opt && strcmp(opt, "0");
    if (use_cuda && (strcmp(opt, "1") || expert_cdsp))
        return linfer_err("invalid or conflicting expert backend", EINVAL);
#ifndef LINFER_ENABLE_CUDA
    if (use_cuda) return linfer_err("CUDA experts not compiled", ENOTSUP);
#endif
    pthread_once(&g_gemm_once, gemm_init_once);
    uint32_t cdsp_fmt = (fmt_tag <= 3u) ? (3u - fmt_tag) : 0u;
    uint32_t bits = (fmt_tag == 7u) ? 7u : ((cdsp_fmt == 0u) ? 8u : (cdsp_fmt == 1u) ? 4u : (cdsp_fmt == 2u) ? 3u : 2u);
    float offset = (fmt_tag == 7u) ? 0.f : ((cdsp_fmt == 0u) ? -128.f : (cdsp_fmt == 1u) ? -8.f : (cdsp_fmt == 2u) ? -4.f : -1.5f);
    uint32_t gb = 8u * ((fmt_tag == 7u) ? 4u : bits), pb = 64u * gb;
    uint32_t tst = (fmt_tag == 7u) ? 2432u : (pb + 128u);
    uint32_t do_fwht = (fmt_tag == 7u && had_block >= 64u && (had_block & (had_block - 1u)) == 0u && (h_dim % had_block) == 0u && (ei % had_block) == 0u)
                     ? had_block
                     : ((had_block == 64u && fmt_tag <= 2u) ? 64u : 0u);
    uint32_t ct_h = h_dim >> 6, ct_ei = ei >> 6, gu_rows = 2u * ei;
    uint64_t gu_one = (uint64_t)(gu_rows >> 6) * ct_h * tst, dn_one = (uint64_t)ct_h * ct_ei * tst;
    LinferBank *b_gu = bank_acquire(gu_bank_id);
    if (!b_gu) return linfer_err("invalid gu_bank_id", EINVAL);
    LinferBank *b_dn = (dn_bank_id == gu_bank_id) ? b_gu : bank_acquire(dn_bank_id);
    if (!b_dn) { bank_release(b_gu); return linfer_err("invalid dn_bank_id", EINVAL); }
    if (gu_off > b_gu->byte_len || (uint64_t)num_exp * gu_one > b_gu->byte_len - gu_off ||
        dn_off > b_dn->byte_len || (uint64_t)num_exp * dn_one > b_dn->byte_len - dn_off) {
        if (b_dn != b_gu) bank_release(b_dn);
        bank_release(b_gu);
        return linfer_err("moe_routed expert slice out of bounds", EINVAL);
    }

    uint32_t tot_hits = m_tok * top_k;
    uint32_t *hit_cnt = (uint32_t *)calloc((size_t)num_exp * 3u + 1u + tot_hits, sizeof(uint32_t));
    float *hit_w = (float *)malloc(((size_t)tot_hits + (size_t)tot_hits * h_dim + num_exp) * sizeof(float));
    uint32_t *sel_e = (uint32_t *)malloc((size_t)tot_hits * sizeof(uint32_t));
    float *sel_w = (float *)malloc((size_t)tot_hits * sizeof(float));
    if (!hit_cnt || !hit_w || !sel_e || !sel_w) {
        free(hit_cnt); free(hit_w); free(sel_e); free(sel_w);
        if (b_dn != b_gu) bank_release(b_dn);
        bank_release(b_gu);
        return linfer_err("moe_routed scratch alloc failed", ENOMEM);
    }
    uint32_t *hit_off = hit_cnt + num_exp, *active_eids = hit_off + num_exp + 1u, *hit_m = active_eids + num_exp;
    float *hit_dn_out = hit_w + tot_hits, *probs = hit_dn_out + (size_t)tot_hits * h_dim;

    const float *x_in = (const float *)lean_sarray_cptr(x_obj), *rlog = (const float *)lean_sarray_cptr(rlog_obj);
    const float *sh_o = (const float *)lean_sarray_cptr(sh_out_obj), *sh_g = (const float *)lean_sarray_cptr(sh_gate_obj);

    for (uint32_t m = 0; m < m_tok; m++) {
        const float *rl = rlog + (size_t)m * num_exp;
        float mx = -1.0e30f, psum = 0.f;
        for (uint32_t e = 0; e < num_exp; e++) if (rl[e] > mx) mx = rl[e];
        for (uint32_t e = 0; e < num_exp; e++) { float p = expf(rl[e] - mx); probs[e] = p; psum += p; }
        float inv_p = (psum > 0.f) ? (1.f / psum) : 0.f;
        for (uint32_t e = 0; e < num_exp; e++) probs[e] *= inv_p;
        float wsum = 0.f;
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t be = 0u; float bp = -1.f;
            for (uint32_t e = 0; e < num_exp; e++) if (probs[e] > bp) { bp = probs[e]; be = e; }
            sel_e[(size_t)m * top_k + k] = be; sel_w[(size_t)m * top_k + k] = bp;
            wsum += bp; probs[be] = -2.f; hit_cnt[be]++;
        }
        float inv_w = (wsum > 0.f) ? (1.f / wsum) : 0.f;
        for (uint32_t k = 0; k < top_k; k++) sel_w[(size_t)m * top_k + k] *= inv_w;
    }
    uint32_t num_active = 0u;
    hit_off[0] = 0u;
    for (uint32_t e = 0; e < num_exp; e++) {
        hit_off[e + 1u] = hit_off[e] + hit_cnt[e];
        if (hit_cnt[e] > 0u) active_eids[num_active++] = e;
        hit_cnt[e] = hit_off[e];
    }
    for (uint32_t m = 0; m < m_tok; m++) {
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t e = sel_e[(size_t)m * top_k + k], pos = hit_cnt[e]++;
            hit_m[pos] = m; hit_w[pos] = sel_w[(size_t)m * top_k + k];
        }
    }
    MoeRoutedCtx mctx = { b_gu, b_dn, gu_off, dn_off, gu_one, dn_one, fmt_tag, cdsp_fmt, bits, gb, pb, tst,
                          do_fwht, h_dim, ei, num_active, offset, active_eids, hit_off, hit_m,
                          NULL, NULL, NULL, hit_dn_out, 0, 0u };
    LinferMoeDesc d = {
        .ctx = &mctx, .x_in = x_in, .gu_bank_id = gu_bank_id, .dn_bank_id = dn_bank_id,
        .fmt_tag = fmt_tag, .m_tokens = m_tok, .num_experts = num_exp, .hits = tot_hits,
        .paged = b_gu->paged || b_dn->paged, .cdsp_h64 = expert_cdsp, .use_cuda = use_cuda,
    };
    int rc = ENOTSUP;
    const LinferBackendVtable *used = linfer_backend_dispatch_moe(&d, &rc);
    if (b_dn != b_gu) bank_release(b_dn);
    bank_release(b_gu);
    if (rc) {
        free(hit_cnt); free(hit_w); free(sel_e); free(sel_w);
        char what[96];
        snprintf(what, sizeof what, "%s expert dispatch failed", used ? used->caps.name : "no backend:");
        return linfer_err(what, rc);
    }

    size_t out_bytes = (size_t)m_tok * h_dim * 4u;
    lean_object *y_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    float *y_out = (float *)lean_sarray_cptr(y_ba);
    for (uint32_t m = 0; m < m_tok; m++) {
        float g = 1.f / (1.f + expf(-sh_g[m]));
        const float *so = sh_o + (size_t)m * h_dim;
        float *yo = y_out + (size_t)m * h_dim;
        for (uint32_t i = 0; i < h_dim; i++) yo[i] = g * so[i];
    }
    for (uint32_t ai = 0; ai < num_active; ai++) {
        uint32_t e = active_eids[ai];
        for (uint32_t p = hit_off[e]; p < hit_off[e + 1u]; p++) {
            float ew = hit_w[p];
            float *yo = y_out + (size_t)hit_m[p] * h_dim;
            const float *dn_y = hit_dn_out + (size_t)p * h_dim;
            for (uint32_t i = 0; i < h_dim; i++) yo[i] += ew * dn_y[i];
        }
    }
    free(hit_cnt); free(hit_w); free(sel_e); free(sel_w);
    return lean_io_result_mk_ok(y_ba);
}

/* GPU-resident sessions (SPEC_CARDS/CUDA_RESIDENT.md, SPEC_CARDS/VULKAN_RESIDENT.md): at most one per process. */
#ifdef LINFER_ENABLE_CUDA
#include "../cuda/share.h"
#include "../cuda/mistral5_cuda.h"
#include "../cuda/cohere_asr.h"
#include "../cuda/qwen35_ocr.h"
#include "../cuda/qwen3_tei.h"
#endif
#ifdef LINFER_ENABLE_VULKAN
#include "../vulkan/resident.h"
#endif
static volatile uint32_t g_resident_refusal_alpha_bits = 0u; /* for one prompt, which takes it and leaves 0: set by the request that holds the session */
#if defined(LINFER_ENABLE_CUDA) || defined(LINFER_ENABLE_VULKAN)
enum { RESIDENT_TOP = 256 /* flag in the width of a step */, RESIDENT_STEP = 8, RESIDENT_VOCAB = 248320, RESIDENT_ROPE = (2048 + 64) * 32 * 8 };
typedef struct {
    const char *name;
    size_t vocab;
    int (*close)(void *);
    int (*prefill)(void *, const int32_t *, int, int, int32_t *);
    int (*draft)(void *, int32_t, int32_t *, float *);
    int (*verify)(void *, const int32_t *, int, int32_t *, float *);
    int (*accept)(void *, int);
    void (*why)(void *, char *, size_t); /* copies the reason of the last failure */
    void (*clear)(void *);
} ResidentOps;
#define RESIDENT_OPS(tag, T, fn, voc) \
    static int tag##_close(void *s) { return fn##_close((T *)s); } \
    static int tag##_prefill(void *s, const int32_t *t, int n, int mtp, int32_t *o) { return fn##_prefill((T *)s, t, n, mtp, o); } \
    static int tag##_draft(void *s, int32_t t, int32_t *o, float *p) { return fn##_draft((T *)s, t, o, p); } \
    static int tag##_verify(void *s, const int32_t *t, int n, int32_t *o, float *l) { return fn##_verify((T *)s, t, n, o, l); } \
    static int tag##_accept(void *s, int n) { return fn##_accept((T *)s, n); } \
    static void tag##_why(void *s, char *out, size_t n) { fn##_why((T *)s, out, n); } \
    static void tag##_clear(void *s) { ((T *)s)->bad = NULL; } \
    static const ResidentOps tag##_ops = { #tag " resident", (size_t)(voc), tag##_close, tag##_prefill, tag##_draft, tag##_verify, tag##_accept, tag##_why, tag##_clear };
#ifdef LINFER_ENABLE_CUDA
_Static_assert((int)RSTEP == (int)RESIDENT_STEP && (int)RVOCAB == (int)RESIDENT_VOCAB && (RMAXPOS + 64) * 32 * 8 == (int)RESIDENT_ROPE, "session limits");
static void linfer_resident_why(LinferResident *r, char *out, size_t n) { snprintf(out, n, "%s", r->err[0] ? r->err : r->bad ? r->bad : "invalid argument"); }
RESIDENT_OPS(cuda, LinferResident, linfer_resident, RESIDENT_VOCAB)

static void linfer_m5_why_fn(LinferMistral5 *r, char *out, size_t n) { snprintf(out, n, "%s", r->err[0] ? r->err : r->bad ? r->bad : "invalid argument"); }
static int m5_cuda_close(void *s) { return linfer_m5_close((LinferMistral5 *)s); }
static int m5_cuda_prefill(void *s, const int32_t *t, int n, int mtp, int32_t *o) {
    uint32_t ab = __atomic_exchange_n(&g_resident_refusal_alpha_bits, 0u, __ATOMIC_ACQ_REL);
    return linfer_m5_prefill((LinferMistral5 *)s, t, n, mtp, ab, o);
}
static int m5_cuda_draft(void *s, int32_t t, int32_t *o, float *p) { return linfer_m5_draft((LinferMistral5 *)s, t, o, p); }
static int m5_cuda_verify(void *s, const int32_t *t, int n, int32_t *o, float *l) { return linfer_m5_verify((LinferMistral5 *)s, t, n, o, l); }
static int m5_cuda_accept(void *s, int n) { return linfer_m5_accept((LinferMistral5 *)s, n); }
static void m5_cuda_why(void *s, char *out, size_t n) { linfer_m5_why_fn((LinferMistral5 *)s, out, n); }
static void m5_cuda_clear(void *s) { ((LinferMistral5 *)s)->bad = NULL; }
static const ResidentOps m5_cuda_ops = {
    "mistral5 cuda resident", LMN5_VOCAB,
    m5_cuda_close, m5_cuda_prefill, m5_cuda_draft, m5_cuda_verify, m5_cuda_accept, m5_cuda_why, m5_cuda_clear
};
#endif
#ifdef LINFER_ENABLE_VULKAN
_Static_assert((int)VSTEP == (int)RESIDENT_STEP && (int)VVOCAB == (int)RESIDENT_VOCAB && (VMAXPOS + 64) * 32 * 8 == (int)RESIDENT_ROPE, "session limits");
RESIDENT_OPS(vulkan, LinferVulkan, linfer_vulkan, RESIDENT_VOCAB)
#endif
#ifdef LINFER_ENABLE_CUDA
static RShare g_share = { .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER }; /* its lock guards sessions of every backend */
static void resident_lock(void) { s_lock(&g_share); }
static void resident_unlock(void) { s_unlock(&g_share); }
#else
static pthread_mutex_t g_resident_mu = PTHREAD_MUTEX_INITIALIZER;
static void resident_lock(void) { pthread_mutex_lock(&g_resident_mu); }
static void resident_unlock(void) { pthread_mutex_unlock(&g_resident_mu); }
#endif
static const ResidentOps *g_resident_ops; /* set while a session is open */
static void *g_resident;
#ifdef LINFER_ENABLE_CUDA
static RShare *resident_share(void) { return g_resident && g_resident_ops == &cuda_ops ? &g_share : NULL; } /* Qwen4 CUDA multi-slot */
static LinferMistral5 *resident_m5(void) { return g_resident && g_resident_ops == &m5_cuda_ops ? (LinferMistral5 *)g_resident : NULL; }
static int m5_s_chats(const LinferMistral5 *r) { int n = 0; for (int i = 0; i < r->chats; ++i) n += r->chat[i].used; return n; }
static int m5_s_crowded(const LinferMistral5 *r) { return r->chats && (g_share.waiting || m5_s_chats(r)); }
static int m5_s_move(LinferMistral5 *r, int32_t *slot) {
    int k = 0;
    while (k < r->chats && r->chat[k].used) ++k;
    r->bad = (k == r->chats) ? "no free slot" : NULL;
    if (!g_share.held || r->bad) return EINVAL;
    int rc = linfer_m5_move(r, k);
    if (rc) return rc;
    g_share.c[k].asked = 0;
    *slot = k;
    s_release(&g_share);
    return 0;
}
static int m5_s_drop(LinferMistral5 *r, int slot) {
    int rc = linfer_m5_drop(r, slot);
    if (!rc) s_tell(&g_share);
    return rc;
}
static void m5_s_run(LinferMistral5 *r) {
    RAsk q[M5_CHATS];
    int n = 0;
    for (int i = 0; i < r->chats; ++i) {
        if (r->chat[i].used) {
            if (!g_share.c[i].asked) return;
            q[n++] = g_share.c[i].q;
        }
    }
    if (!n) return;
    int rc = linfer_m5_shared(r, n, q);
    for (int i = 0; i < n; ++i) {
        int k = q[i].slot;
        g_share.c[k].asked = 0;
        g_share.c[k].rc = rc;
        g_share.c[k].q = q[i];
    }
    ++g_share.steps;
    s_tell(&g_share);
}
static int m5_s_step(LinferMistral5 *r, int slot, int32_t tok, int width, RTop *top, RAsk *out) {
    r->bad = NULL;
    if (r->err[0]) return EIO;
    if (slot < 0 || slot >= r->chats || !r->chat[slot].used || g_share.c[slot].asked || width < 1 || width > M5_STEP)
        return EINVAL;
    r->bad = r->chat[slot].open ? "a step is still open"
           : (tok < 0 || tok >= LMN5_VOCAB) ? "token out of range"
           : (r->chat[slot].pos > r->maxpos - 1) ? "context limit reached" : NULL;
    if (r->bad) return EINVAL;
    g_share.c[slot].q = (RAsk){ .slot = slot, .width = width, .tok = { tok }, .top = top };
    g_share.c[slot].asked = 1;
    m5_s_run(r);
    while (g_share.c[slot].asked) {
        s_wait(&g_share);
        if (!g_share.c[slot].asked) break;
        if (r->err[0]) { g_share.c[slot].asked = 0; return EIO; }
        m5_s_run(r);
    }
    *out = g_share.c[slot].q;
    return g_share.c[slot].rc;
}
static void m5_s_between(void *p) {
    LinferMistral5 *r = (LinferMistral5 *)p;
    uint64_t k = g_share.steps;
    while (m5_s_chats(r) && g_share.steps == k && !r->err[0]) s_wait(&g_share);
}
#endif

static lean_obj_res resident_done(int rc, lean_object *value) { /* called with the lock held; consumes value */
    char msg[256], why[176] = "no open session";
    if (rc && g_resident) g_resident_ops->why(g_resident, why, sizeof why);
    if (rc) snprintf(msg, sizeof msg, "%s: %s (errno %d)", g_resident ? g_resident_ops->name : "resident", why, rc);
    resident_unlock();
    if (!rc) return lean_io_result_mk_ok(value);
    lean_dec(value);
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}
/* Open the backend that LINFER_RESIDENT names. A failed session is returned too: it holds the message. */
static int resident_start(const ResidentOps **ops, void **s, const char **why, const char *model, const char *engram, const float *rope) {
    const char *b = getenv("LINFER_RESIDENT");
    (void)model; (void)engram; (void)rope;
    *why = "built without this backend (-KlinferCuda=1, -KlinferVulkan=1)";
    if (!b || !strcmp(b, "cuda")) {
#ifdef LINFER_ENABLE_CUDA
        uint32_t magic = 0;
        int mfd = open(model, O_RDONLY | O_CLOEXEC);
        if (mfd >= 0) {
            if (pread(mfd, &magic, 4, 0) != 4) magic = 0;
            close(mfd);
        }
        if (magic == LMN5_MAGIC) {
            LinferMistral5 *m5 = NULL;
            int rc = linfer_m5_open(&m5, model);
            *ops = &m5_cuda_ops; *s = m5;
            return rc;
        }
        LinferResident *r = NULL;
        int rc = linfer_resident_open(&r, model, engram, rope);
        *ops = &cuda_ops; *s = r;
        return rc;
#endif
    } else if (!strcmp(b, "vulkan")) {
#ifdef LINFER_ENABLE_VULKAN
        const char *mib = getenv("LINFER_VULKAN_CACHE_MIB"), *driver = getenv("LINFER_VULKAN_DRIVER"), *ahead = getenv("LINFER_VULKAN_QUEUE_AHEAD"), *guess = getenv("LINFER_VULKAN_PREFETCH");
        int n = mib ? 0 : 1024;
        const char *p = mib;
        for (; p && *p >= '0' && *p <= '9' && n < 100000; p++) n = 10 * n + (*p - '0');
        if (mib && (*p || n < 1)) { *why = "LINFER_VULKAN_CACHE_MIB is not a size in MiB"; return EINVAL; }
        if (ahead && strcmp(ahead, "0") && strcmp(ahead, "1")) { *why = "LINFER_VULKAN_QUEUE_AHEAD must be 0 or 1"; return EINVAL; }
        if (guess && strcmp(guess, "0") && strcmp(guess, "1")) { *why = "LINFER_VULKAN_PREFETCH must be 0 or 1"; return EINVAL; }
        LinferVulkan *r = NULL;
        int rc = linfer_vulkan_open(&r, model, engram, rope, n, driver ? driver : "libvulkan.so.1", getenv("LINFER_VULKAN_GUARD"), ahead && *ahead == '1', guess && *guess == '1');
        *ops = &vulkan_ops; *s = r;
        return rc;
#endif
    } else *why = "LINFER_RESIDENT must be cuda or vulkan";
    return ENOTSUP;
}
LEAN_EXPORT lean_obj_res linfer_resident_session_open(b_lean_obj_arg model, b_lean_obj_arg engram, b_lean_obj_arg rope) {
    if (strlen(lean_string_cstr(model)) + 1 != lean_string_size(model) || strlen(lean_string_cstr(engram)) + 1 != lean_string_size(engram))
        return linfer_err("resident open: NUL in path", EINVAL);
    resident_lock();
    if (g_resident || lean_sarray_size(rope) != RESIDENT_ROPE) {
        resident_unlock();
        return linfer_err("resident session already open or bad rotary table", EINVAL);
    }
    const ResidentOps *ops = NULL;
    void *s = NULL;
    const char *why = NULL;
    int rc = resident_start(&ops, &s, &why, lean_string_cstr(model), lean_string_cstr(engram), (const float *)lean_sarray_cptr(rope));
    if (!rc) {
        g_resident_ops = ops; g_resident = s;
#ifdef LINFER_ENABLE_CUDA
        if (resident_share()) { g_share.r = s; g_share.r->between = s_between; g_share.r->between_arg = &g_share; }
        else if (resident_m5()) { LinferMistral5 *m5 = resident_m5(); m5->between = m5_s_between; m5->between_arg = m5; }
#endif
        return resident_done(0, lean_box(0));
    }
    char msg[256], own[176]; /* a failed session never becomes visible to other calls */
    if (s) ops->why(s, own, sizeof own);
    snprintf(msg, sizeof msg, "%s: %s (errno %d)", ops ? ops->name : "resident", s ? own : ops ? "out of memory" : why, rc);
    if (s) ops->close(s);
    resident_unlock();
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}
LEAN_EXPORT lean_obj_res linfer_resident_session_close(uint32_t tag) {
    (void)tag;
    resident_lock();
#ifdef LINFER_ENABLE_CUDA
    if (resident_share() && (g_share.held || g_share.waiting || s_chats(&g_share))) { resident_unlock(); return linfer_err("resident close: in use", EBUSY); }
    if (resident_m5() && (g_share.held || g_share.waiting || m5_s_chats(resident_m5()))) { resident_unlock(); return linfer_err("resident close: in use", EBUSY); }
    g_share.r = NULL;
#endif
    int rc = g_resident ? g_resident_ops->close(g_resident) : 0;
    g_resident = NULL;
    resident_unlock();
    return rc ? linfer_err("resident close", rc) : lean_io_result_mk_ok(lean_box(0));
}
/* `mtp`: 1 fills the drafter's cache, 2 runs the whole prompt even if its start is kept from an earlier one */
static void resident_fresh(uint32_t mtp) {
#ifdef LINFER_ENABLE_CUDA
    if (resident_share()) g_share.r->fresh = (mtp & 2) != 0;
    if (resident_m5()) resident_m5()->fresh = (mtp & 2) != 0;
#endif
    (void)mtp;
}
LEAN_EXPORT lean_obj_res linfer_resident_session_prefill(b_lean_obj_arg tokens, uint32_t mtp) {
    int32_t next = 0;
    resident_lock();
    resident_fresh(mtp); mtp &= 1;
    if (g_resident) g_resident_ops->clear(g_resident);
    size_t n = lean_sarray_size(tokens) / 4;
    int rc = !g_resident || !n || n > INT_MAX || lean_sarray_size(tokens) % 4 ? EINVAL
             : g_resident_ops->prefill(g_resident, (const int32_t *)lean_sarray_cptr(tokens), (int)n, mtp != 0, &next);
    return resident_done(rc, lean_box_uint32((uint32_t)next));
}
LEAN_EXPORT lean_obj_res linfer_resident_session_prefill_mm(b_lean_obj_arg tokens, b_lean_obj_arg images, uint32_t mtp) {
    int32_t next = 0, exp_len = 0;
    resident_lock();
    resident_fresh(mtp); mtp &= 1;
    if (g_resident) g_resident_ops->clear(g_resident);
    size_t n = lean_sarray_size(tokens) / 4;
    size_t ilen = lean_sarray_size(images);
    int rc = EINVAL;
    if (g_resident && n && n <= INT_MAX && lean_sarray_size(tokens) % 4 == 0) {
#ifdef LINFER_ENABLE_CUDA
        if (g_resident_ops == &cuda_ops) {
            rc = linfer_resident_prefill_mm((LinferResident *)g_resident, (const int32_t *)lean_sarray_cptr(tokens),
                                            (int)n, ilen ? lean_sarray_cptr(images) : NULL, ilen, mtp != 0, &next, &exp_len);
        } else if (g_resident_ops == &m5_cuda_ops) {
            uint32_t ab = __atomic_exchange_n(&g_resident_refusal_alpha_bits, 0u, __ATOMIC_ACQ_REL);
            rc = linfer_m5_prefill_mm((LinferMistral5 *)g_resident, (const int32_t *)lean_sarray_cptr(tokens),
                                      (int)n, ilen ? lean_sarray_cptr(images) : NULL, ilen, mtp != 0, ab, &next, &exp_len);
        } else
#endif
        if (ilen == 0) {
            exp_len = (int32_t)n;
            rc = g_resident_ops->prefill(g_resident, (const int32_t *)lean_sarray_cptr(tokens), (int)n, mtp != 0, &next);
        } else {
            rc = ENOTSUP;
        }
    }
    uint64_t packed = ((uint64_t)(uint32_t)exp_len << 32) | (uint64_t)(uint32_t)next;
    return resident_done(rc, lean_box_uint64(packed));
}
LEAN_EXPORT lean_obj_res linfer_resident_session_draft(uint32_t token) { /* low half: token, high half: probability bits */
    int32_t next = 0;
    float prob = 0.f;
    uint32_t bits;
    resident_lock();
    if (g_resident) g_resident_ops->clear(g_resident);
    int rc = g_resident ? g_resident_ops->draft(g_resident, (int32_t)token, &next, &prob) : EINVAL;
    memcpy(&bits, &prob, 4);
    return resident_done(rc, lean_box_uint64((uint64_t)bits << 32 | (uint32_t)next));
}
LEAN_EXPORT lean_obj_res linfer_resident_session_verify(b_lean_obj_arg tokens, uint32_t logits) { /* n UInt32 tokens, then n rows of logits if asked, or for 2 the best tokens after each */
    size_t n = lean_sarray_size(tokens) / 4;
    resident_lock();
    if (g_resident) g_resident_ops->clear(g_resident);
    if (!g_resident || !n || n > RESIDENT_STEP || lean_sarray_size(tokens) % 4) return resident_done(EINVAL, lean_box(0));
    if (logits == 2) {
#ifdef LINFER_ENABLE_CUDA
        if (resident_m5() || resident_share()) {
            size_t size = 4 * n + n * RTOP * sizeof(RTop);
            lean_object *best = lean_alloc_sarray(1, size, size);
            uint8_t *b = lean_sarray_cptr(best);
            const int32_t *t = (const int32_t *)lean_sarray_cptr(tokens);
            RTop *to = (RTop *)(b + 4 * n);
            return resident_done(resident_m5() ? linfer_m5_verify_top(resident_m5(), t, (int)n, (int32_t *)b, NULL, to) : linfer_resident_verify_top(g_share.r, t, (int)n, (int32_t *)b, NULL, to), best);
        }
#endif
        return resident_done(ENOTSUP, lean_box(0));
    }
    size_t bytes = 4 * n + (logits ? 4ull * n * g_resident_ops->vocab : 0);
    lean_object *out = lean_alloc_sarray(1, bytes, bytes);
    uint8_t *p = lean_sarray_cptr(out);
    int rc = g_resident_ops->verify(g_resident, (const int32_t *)lean_sarray_cptr(tokens), (int)n, (int32_t *)p, logits ? (float *)(p + 4 * n) : NULL);
    return resident_done(rc, out);
}
LEAN_EXPORT lean_obj_res linfer_resident_session_accept(uint32_t n) {
    resident_lock();
    if (g_resident) g_resident_ops->clear(g_resident);
    int rc = g_resident && n <= RESIDENT_STEP ? g_resident_ops->accept(g_resident, (int)n) : EINVAL;
    return resident_done(rc, lean_box(0));
}
LEAN_EXPORT lean_obj_res linfer_resident_session_set_alpha(uint32_t alpha_bits) {
    __atomic_store_n(&g_resident_refusal_alpha_bits, alpha_bits, __ATOMIC_RELEASE);
    return lean_io_result_mk_ok(lean_box(0));
}
/* Parallel chats: see cuda/share.h. Other backends run one request at a time, so taking and releasing their session does nothing. */
#ifdef LINFER_ENABLE_CUDA
#define SHARED(call, m5call, alone) (resident_share() ? (call) : resident_m5() ? (m5call) : (alone))
#else
#define SHARED(call, m5call, alone) (alone)
#endif
#define RESIDENT_CHAT(name, params, type, call, box) \
    LEAN_EXPORT lean_obj_res name params { \
        type out = 0; \
        resident_lock(); \
        if (g_resident) g_resident_ops->clear(g_resident); \
        const int rc = g_resident ? (call) : EINVAL; \
        return resident_done(rc, box); \
    }
RESIDENT_CHAT(linfer_resident_session_chats, (uint32_t n), int, ((void)n, SHARED(n <= RCHATS ? linfer_resident_chats(g_share.r, (int)n) : EINVAL, n <= M5_CHATS ? linfer_m5_chats(resident_m5(), (int)n) : EINVAL, ENOTSUP)), ((void)out, lean_box(0)))
RESIDENT_CHAT(linfer_resident_session_take, (uint32_t tag), int, ((void)tag, SHARED((s_take(&g_share), 0), (s_take(&g_share), 0), 0)), ((void)out, lean_box(0)))
RESIDENT_CHAT(linfer_resident_session_release, (uint32_t tag), int, ((void)tag, SHARED((s_release(&g_share), 0), (s_release(&g_share), 0), 0)), ((void)out, lean_box(0)))
RESIDENT_CHAT(linfer_resident_session_crowded, (uint32_t tag), int, ((void)tag, SHARED((out = s_crowded(&g_share), 0), (out = m5_s_crowded(resident_m5()), 0), 0)), lean_box_uint32((uint32_t)out))
RESIDENT_CHAT(linfer_resident_session_reused, (uint32_t tag), int, ((void)tag, SHARED((out = g_share.r->reused, 0), (out = resident_m5()->reused, 0), 0)), lean_box_uint32((uint32_t)out))
RESIDENT_CHAT(linfer_resident_session_top, (uint32_t tag), int, ((void)tag, SHARED((out = RTOP, 0), (out = RTOP, 0), 0)), lean_box_uint32((uint32_t)out))
RESIDENT_CHAT(linfer_resident_session_move, (uint32_t tag), int32_t, ((void)tag, SHARED(s_move(&g_share, &out), m5_s_move(resident_m5(), &out), ENOTSUP)), lean_box_uint32((uint32_t)out))
#ifdef LINFER_ENABLE_CUDA
static int resident_step(uint32_t slot, uint32_t tok, uint32_t width, lean_object **out) { /* n tokens, the n greedy tokens after them, the number of drafts made; with RESIDENT_TOP in width also the best tokens after each */
    RAsk q;
    const int sampled = (width & RESIDENT_TOP) != 0;
    RTop top[RSTEP * RTOP];
    width &= ~(uint32_t)RESIDENT_TOP;
    int rc = EINVAL;
    if (resident_share()) rc = (slot < RCHATS && width <= RSTEP) ? s_step_top(&g_share, (int)slot, (int32_t)tok, (int)width, sampled ? top : NULL, &q) : EINVAL;
    else if (resident_m5()) rc = (slot < M5_CHATS && width <= M5_STEP) ? m5_s_step(resident_m5(), (int)slot, (int32_t)tok, (int)width, sampled ? top : NULL, &q) : EINVAL;
    if (rc) return rc;
    const size_t best = sampled ? (size_t)q.n * RTOP * sizeof *top : 0, size = 8 * (size_t)q.n + 4 + best;
    *out = lean_alloc_sarray(1, size, size); uint8_t *p = lean_sarray_cptr(*out); const uint32_t d = (uint32_t)q.drafted;
    memcpy(p, q.tok, 4 * q.n); memcpy(p + 4 * q.n, q.next, 4 * q.n); memcpy(p + 8 * q.n, &d, 4); if (best) memcpy(p + 8 * q.n + 4, top, best); return 0;
}
#endif
RESIDENT_CHAT(linfer_resident_session_step, (uint32_t slot, uint32_t tok, uint32_t width), lean_object *, ((void)slot, (void)tok, (void)width, SHARED(resident_step(slot, tok, width, &out), resident_step(slot, tok, width, &out), ENOTSUP)), out ? out : lean_box(0))
RESIDENT_CHAT(linfer_resident_session_keep, (uint32_t slot, uint32_t n), int, ((void)slot, (void)n, SHARED(slot < RCHATS && n <= RSTEP ? linfer_resident_keep(g_share.r, (int)slot, (int)n) : EINVAL, slot < M5_CHATS && n <= M5_STEP ? linfer_m5_keep(resident_m5(), (int)slot, (int)n) : EINVAL, ENOTSUP)), ((void)out, lean_box(0)))
RESIDENT_CHAT(linfer_resident_session_drop, (uint32_t slot), int, ((void)slot, SHARED(slot < RCHATS ? s_drop(&g_share, (int)slot) : EINVAL, slot < M5_CHATS ? m5_s_drop(resident_m5(), (int)slot) : EINVAL, ENOTSUP)), ((void)out, lean_box(0)))

#ifdef LINFER_ENABLE_CUDA
static LinferCohereAsr g_cohere_asr;
static int g_cohere_asr_open = 0;
static pthread_mutex_t g_cohere_asr_open_mu = PTHREAD_MUTEX_INITIALIZER;

static void asr_sse_piece_cb(const char *piece, size_t len, void *user) {
    int fd = *(const int *)user;
    if (fd <= 0 || len == 0) return;
    char esc[1024];
    size_t eo = 0;
    for (size_t i = 0; i < len && eo + 8 < sizeof(esc); ++i) {
        unsigned char c = (unsigned char)piece[i];
        if (c == '"') { esc[eo++] = '\\'; esc[eo++] = '"'; }
        else if (c == '\\') { esc[eo++] = '\\'; esc[eo++] = '\\'; }
        else if (c == '\n') { esc[eo++] = '\\'; esc[eo++] = 'n'; }
        else if (c == '\r') { esc[eo++] = '\\'; esc[eo++] = 'r'; }
        else if (c == '\t') { esc[eo++] = '\\'; esc[eo++] = 't'; }
        else if (c >= 0x20u) { esc[eo++] = (char)c; }
    }
    esc[eo] = '\0';
    char pkt[1280];
    int n = snprintf(
        pkt, sizeof(pkt),
        "data: {\"id\":\"chatcmpl-asr\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"}}]}\n\n",
        esc
    );
    if (n <= 0) return;
    size_t total = (size_t)n < sizeof(pkt) ? (size_t)n : sizeof(pkt) - 1u;
    size_t off = 0;
    while (off < total) {
        ssize_t w = send(fd, pkt + off, total - off, MSG_NOSIGNAL);
        if (w > 0) off += (size_t)w;
        else if (w < 0 && errno == EINTR) continue;
        else break;
    }
}

LEAN_EXPORT lean_obj_res linfer_cohere_asr_session_open(b_lean_obj_arg path) {
    if (strlen(lean_string_cstr(path)) + 1 != lean_string_size(path))
        return linfer_err("cohere asr open: NUL in path", EINVAL);
    pthread_mutex_lock(&g_cohere_asr_open_mu);
    if (g_cohere_asr_open) {
        pthread_mutex_unlock(&g_cohere_asr_open_mu);
        return linfer_err("cohere asr session already open", EBUSY);
    }
    int rc = linfer_cohere_asr_open(&g_cohere_asr, lean_string_cstr(path));
    if (rc == 0) g_cohere_asr_open = 1;
    pthread_mutex_unlock(&g_cohere_asr_open_mu);
    return rc ? linfer_err("cohere asr open", rc) : lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_cohere_asr_session_close(uint32_t tag) {
    (void)tag;
    pthread_mutex_lock(&g_cohere_asr_open_mu);
    if (g_cohere_asr_open) {
        linfer_cohere_asr_close(&g_cohere_asr);
        g_cohere_asr_open = 0;
    }
    pthread_mutex_unlock(&g_cohere_asr_open_mu);
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_cohere_asr_session_transcribe(
    b_lean_obj_arg audio, b_lean_obj_arg lang, uint32_t clean_mode, uint32_t want_words, uint32_t stream_fd
) {
    if (!g_cohere_asr_open) return linfer_err("cohere asr not open", EINVAL);
    if (!lean_is_sarray(audio)) return linfer_err("cohere asr audio is not ByteArray", EINVAL);
    const uint8_t *abuf = lean_sarray_cptr(audio);
    size_t alen = lean_sarray_size(audio);
    const char *lstr = lean_string_cstr(lang);
    int sfd = (int)stream_fd;
    LinferAsrResult res;
    int rc = linfer_cohere_asr_transcribe(
        &g_cohere_asr, abuf, alen, lstr, clean_mode != 0, want_words != 0,
        sfd > 0 ? asr_sse_piece_cb : NULL, sfd > 0 ? &sfd : NULL, &res
    );
    if (rc != 0) return linfer_err("cohere asr transcribe", rc);

    uint32_t lang_len = (uint32_t)strlen(res.detected_lang);
    uint32_t text_len = res.text ? (uint32_t)strlen(res.text) : 0u;
    uint32_t n_words = (uint32_t)(res.n_words > 0 ? res.n_words : 0);
    size_t words_bytes = 0;
    for (uint32_t i = 0; i < n_words; ++i) {
        words_bytes += 12u + strlen(res.words[i].word);
    }
    size_t total = 20u + (size_t)lang_len + (size_t)text_len + words_bytes;
    lean_object *out = lean_alloc_sarray(1, total, total);
    uint8_t *p = lean_sarray_cptr(out);
    uint32_t was_auto = (uint32_t)(res.lang_was_auto ? 1u : 0u);
    uint32_t dur_ms = (uint32_t)(res.duration_s >= 0.f ? (res.duration_s * 1000.f + 0.5f) : 0.f);
    memcpy(p + 0, &was_auto, 4);
    memcpy(p + 4, &dur_ms, 4);
    memcpy(p + 8, &lang_len, 4);
    memcpy(p + 12, &text_len, 4);
    memcpy(p + 16, &n_words, 4);
    size_t o = 20u;
    if (lang_len) { memcpy(p + o, res.detected_lang, lang_len); o += lang_len; }
    if (text_len) { memcpy(p + o, res.text, text_len); o += text_len; }
    for (uint32_t i = 0; i < n_words; ++i) {
        uint32_t scs = (uint32_t)(res.words[i].start_s >= 0.f ? (res.words[i].start_s * 100.f + 0.5f) : 0.f);
        uint32_t ecs = (uint32_t)(res.words[i].end_s >= 0.f ? (res.words[i].end_s * 100.f + 0.5f) : 0.f);
        uint32_t wl = (uint32_t)strlen(res.words[i].word);
        memcpy(p + o, &scs, 4); o += 4;
        memcpy(p + o, &ecs, 4); o += 4;
        memcpy(p + o, &wl, 4);  o += 4;
        if (wl) { memcpy(p + o, res.words[i].word, wl); o += wl; }
    }
    linfer_cohere_asr_free_result(&res);
    return lean_io_result_mk_ok(out);
}

static LinferOcrSession *g_qwen35_ocr = NULL;
static pthread_mutex_t g_qwen35_ocr_open_mu = PTHREAD_MUTEX_INITIALIZER;

static void ocr_sse_piece_cb(const char *piece, size_t len, void *user) {
    int fd = *(const int *)user;
    if (fd <= 0 || len == 0) return;
    char esc[1024];
    size_t eo = 0;
    for (size_t i = 0; i < len && eo + 8 < sizeof(esc); ++i) {
        unsigned char c = (unsigned char)piece[i];
        if (c == '"') { esc[eo++] = '\\'; esc[eo++] = '"'; }
        else if (c == '\\') { esc[eo++] = '\\'; esc[eo++] = '\\'; }
        else if (c == '\n') { esc[eo++] = '\\'; esc[eo++] = 'n'; }
        else if (c == '\r') { esc[eo++] = '\\'; esc[eo++] = 'r'; }
        else if (c == '\t') { esc[eo++] = '\\'; esc[eo++] = 't'; }
        else if (c >= 0x20u) { esc[eo++] = (char)c; }
    }
    esc[eo] = '\0';
    char pkt[1280];
    int n = snprintf(
        pkt, sizeof(pkt),
        "data: {\"id\":\"chatcmpl-ocr\",\"object\":\"chat.completion.chunk\",\"model\":\"lighton-ocr-3-4b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
        esc
    );
    if (n <= 0) return;
    size_t total = (size_t)n < sizeof(pkt) ? (size_t)n : sizeof(pkt) - 1u;
    size_t off = 0;
    while (off < total) {
        ssize_t w = send(fd, pkt + off, total - off, MSG_NOSIGNAL);
        if (w > 0) off += (size_t)w;
        else if (w < 0 && errno == EINTR) continue;
        else break;
    }
}

LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_open(
    b_lean_obj_arg locr_path, b_lean_obj_arg vit_path, b_lean_obj_arg lora_path
) {
    const char *lp = lean_string_cstr(locr_path);
    const char *vp = lean_string_cstr(vit_path);
    const char *ap = lean_string_cstr(lora_path);
    if (strlen(lp) + 1 != lean_string_size(locr_path) ||
        strlen(vp) + 1 != lean_string_size(vit_path) ||
        strlen(ap) + 1 != lean_string_size(lora_path))
        return linfer_err("qwen35 ocr open: NUL in path", EINVAL);
    pthread_mutex_lock(&g_qwen35_ocr_open_mu);
    if (g_qwen35_ocr != NULL) {
        pthread_mutex_unlock(&g_qwen35_ocr_open_mu);
        return linfer_err("qwen35 ocr session already open", EBUSY);
    }
    int rc = linfer_qwen35_ocr_open(
        &g_qwen35_ocr,
        lp,
        vp[0] ? vp : NULL,
        ap[0] ? ap : NULL
    );
    pthread_mutex_unlock(&g_qwen35_ocr_open_mu);
    return rc ? linfer_err("qwen35 ocr open", rc) : lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_close(uint32_t tag) {
    (void)tag;
    pthread_mutex_lock(&g_qwen35_ocr_open_mu);
    if (g_qwen35_ocr != NULL) {
        linfer_qwen35_ocr_close(g_qwen35_ocr);
        g_qwen35_ocr = NULL;
    }
    pthread_mutex_unlock(&g_qwen35_ocr_open_mu);
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_reload_lora(
    b_lean_obj_arg lora_path, uint32_t force
) {
    const char *ap = lean_string_cstr(lora_path);
    if (strlen(ap) + 1 != lean_string_size(lora_path))
        return linfer_err("qwen35 ocr reload lora: NUL in path", EINVAL);
    if (!g_qwen35_ocr) return linfer_err("qwen35 ocr not open", EINVAL);
    int rc = linfer_qwen35_ocr_reload_lora(g_qwen35_ocr, ap, force != 0);
    if (rc != 0) return linfer_err("qwen35 ocr reload lora", rc);
    char info[160];
    pthread_mutex_lock(&g_qwen35_ocr->mu);
    snprintf(info, sizeof(info), "%d:%s", g_qwen35_ocr->lora_active ? 1 : 0, g_qwen35_ocr->lora_name);
    pthread_mutex_unlock(&g_qwen35_ocr->mu);
    return lean_io_result_mk_ok(lean_mk_string(info));
}

LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_run(
    b_lean_obj_arg img, uint32_t max_tokens, uint32_t max_edge, b_lean_obj_arg lora_override, uint32_t stream_fd
) {
    if (!g_qwen35_ocr) return linfer_err("qwen35 ocr not open", EINVAL);
    if (!lean_is_sarray(img)) return linfer_err("qwen35 ocr img is not ByteArray", EINVAL);
    const char *ov = lean_string_cstr(lora_override);
    if (strlen(ov) + 1 != lean_string_size(lora_override))
        return linfer_err("qwen35 ocr run: NUL in lora_override", EINVAL);
    const char *ov_arg = NULL;
    if (ov[0] != '\0') {
        ov_arg = (strcmp(ov, "__NONE__") == 0) ? "" : ov;
    }
    const uint8_t *ibuf = lean_sarray_cptr(img);
    size_t ilen = lean_sarray_size(img);
    int sfd = (int)stream_fd;
    LinferOcrResult res;
    int rc = linfer_qwen35_ocr_run(
        g_qwen35_ocr, ibuf, ilen, NULL, 0,
        (int)max_tokens, (int)max_edge, ov_arg,
        sfd > 0 ? ocr_sse_piece_cb : NULL, sfd > 0 ? &sfd : NULL, &res
    );
    if (rc != 0) return linfer_err("qwen35 ocr run", rc);

    uint32_t lname_len = (uint32_t)strlen(res.lora_name);
    uint32_t text_len = res.text ? (uint32_t)strlen(res.text) : 0u;
    size_t total = 44u + (size_t)lname_len + (size_t)text_len;
    lean_object *out = lean_alloc_sarray(1, total, total);
    uint8_t *p = lean_sarray_cptr(out);
    uint32_t u_nvis = (uint32_t)(res.visual_tokens > 0 ? res.visual_tokens : 0);
    uint32_t u_ptok = (uint32_t)(res.prompt_tokens > 0 ? res.prompt_tokens : 0);
    uint32_t u_gtok = (uint32_t)(res.generated_tokens > 0 ? res.generated_tokens : 0);
    uint32_t u_step = (uint32_t)(res.verify_steps > 0 ? res.verify_steps : 0);
    uint32_t u_lact = (uint32_t)(res.lora_active ? 1u : 0u);
    uint32_t u_vit  = (uint32_t)(res.vit_ms >= 0.0 ? (res.vit_ms * 1000.0 + 0.5) : 0.0);
    uint32_t u_pf   = (uint32_t)(res.prefill_ms >= 0.0 ? (res.prefill_ms * 1000.0 + 0.5) : 0.0);
    uint32_t u_dec  = (uint32_t)(res.decode_ms >= 0.0 ? (res.decode_ms * 1000.0 + 0.5) : 0.0);
    uint32_t u_tot  = (uint32_t)(res.elapsed_ms >= 0.0 ? (res.elapsed_ms * 1000.0 + 0.5) : 0.0);
    memcpy(p +  0, &u_nvis, 4);
    memcpy(p +  4, &u_ptok, 4);
    memcpy(p +  8, &u_gtok, 4);
    memcpy(p + 12, &u_step, 4);
    memcpy(p + 16, &u_lact, 4);
    memcpy(p + 20, &u_vit,  4);
    memcpy(p + 24, &u_pf,   4);
    memcpy(p + 28, &u_dec,  4);
    memcpy(p + 32, &u_tot,  4);
    memcpy(p + 36, &lname_len, 4);
    memcpy(p + 40, &text_len,  4);
    size_t o = 44u;
    if (lname_len) { memcpy(p + o, res.lora_name, lname_len); o += lname_len; }
    if (text_len)  { memcpy(p + o, res.text, text_len); o += text_len; }
    linfer_qwen35_ocr_free_result(&res);
    return lean_io_result_mk_ok(out);
}

static LinferTeiSession *g_qwen3_tei = NULL;
static pthread_mutex_t g_qwen3_tei_open_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    char *data;
    size_t len, cap;
    int oom;
} TeiStrBuf;

static int tei_sb_reserve(TeiStrBuf *b, size_t add) {
    if (b->oom) return -1;
    if (b->len + add + 1u <= b->cap) return 0;
    size_t nc = b->cap ? b->cap * 2u : 4096u;
    while (nc < b->len + add + 1u) nc *= 2u;
    char *np = (char *)realloc(b->data, nc);
    if (!np) { b->oom = 1; return -1; }
    b->data = np;
    b->cap = nc;
    return 0;
}

static void tei_sb_append(TeiStrBuf *b, const char *s, size_t n) {
    if (n == 0 || tei_sb_reserve(b, n) != 0) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void tei_sb_cstr(TeiStrBuf *b, const char *s) {
    tei_sb_append(b, s, strlen(s));
}

static void tei_sb_char(TeiStrBuf *b, char c) {
    tei_sb_append(b, &c, 1u);
}

static void tei_sb_json_escaped(TeiStrBuf *b, const char *s, size_t n) {
    static const char k_hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') tei_sb_append(b, "\\\"", 2u);
        else if (c == '\\') tei_sb_append(b, "\\\\", 2u);
        else if (c == '\n') tei_sb_append(b, "\\n", 2u);
        else if (c == '\r') tei_sb_append(b, "\\r", 2u);
        else if (c == '\t') tei_sb_append(b, "\\t", 2u);
        else if (c == '\b') tei_sb_append(b, "\\b", 2u);
        else if (c == '\f') tei_sb_append(b, "\\f", 2u);
        else if (c < 0x20u) {
            char u[6] = { '\\', 'u', '0', '0', k_hex[c >> 4], k_hex[c & 15u] };
            tei_sb_append(b, u, 6u);
        } else {
            tei_sb_char(b, (char)c);
        }
    }
}

static void tei_sb_float(TeiStrBuf *b, float v) {
    if (!isfinite(v)) v = 0.0f;
    char tmp[48];
    int n = snprintf(tmp, sizeof(tmp), "%.8g", (double)v);
    if (n > 0) tei_sb_append(b, tmp, (size_t)n < sizeof(tmp) ? (size_t)n : sizeof(tmp) - 1u);
    else tei_sb_char(b, '0');
}

static void tei_sb_base64(TeiStrBuf *b, const uint8_t *src, size_t n) {
    static const char k_b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t out_n = ((n + 2u) / 3u) * 4u;
    if (tei_sb_reserve(b, out_n) != 0) return;
    char *dst = b->data + b->len;
    size_t o = 0, i = 0;
    for (; i + 3u <= n; i += 3u) {
        uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1u] << 8) | (uint32_t)src[i + 2u];
        dst[o++] = k_b64[(v >> 18) & 63u];
        dst[o++] = k_b64[(v >> 12) & 63u];
        dst[o++] = k_b64[(v >> 6) & 63u];
        dst[o++] = k_b64[v & 63u];
    }
    if (i < n) {
        uint32_t v = (uint32_t)src[i] << 16;
        if (i + 1u < n) v |= (uint32_t)src[i + 1u] << 8;
        dst[o++] = k_b64[(v >> 18) & 63u];
        dst[o++] = k_b64[(v >> 12) & 63u];
        dst[o++] = (i + 1u < n) ? k_b64[(v >> 6) & 63u] : '=';
        dst[o++] = '=';
    }
    b->len += o;
    b->data[b->len] = '\0';
}

static int tei_unpack_docs(
    const uint8_t *buf, size_t sz,
    const char ***out_ptrs, size_t **out_lens, int *out_n
) {
    if (sz < 4u) return EINVAL;
    uint32_t n = 0;
    memcpy(&n, buf, 4u);
    if (n > 4096u) return EINVAL;
    *out_n = (int)n;
    if (n == 0u) { *out_ptrs = NULL; *out_lens = NULL; return 0; }
    const char **ptrs = (const char **)malloc((size_t)n * sizeof(char *));
    size_t *lens = (size_t *)malloc((size_t)n * sizeof(size_t));
    if (!ptrs || !lens) { free((void *)ptrs); free(lens); return ENOMEM; }
    size_t cur = 4u;
    for (uint32_t i = 0; i < n; ++i) {
        if (cur + 4u > sz) { free((void *)ptrs); free(lens); return EINVAL; }
        uint32_t sl = 0;
        memcpy(&sl, buf + cur, 4u);
        cur += 4u;
        if (cur + (size_t)sl > sz) { free((void *)ptrs); free(lens); return EINVAL; }
        ptrs[i] = (const char *)(buf + cur);
        lens[i] = (size_t)sl;
        cur += (size_t)sl;
    }
    if (cur != sz) { free((void *)ptrs); free(lens); return EINVAL; }
    *out_ptrs = ptrs;
    *out_lens = lens;
    return 0;
}

typedef struct {
    int index;
    float score;
} TeiRankedItem;

static int tei_cmp_ranked_desc(const void *a, const void *b) {
    const TeiRankedItem *x = (const TeiRankedItem *)a;
    const TeiRankedItem *y = (const TeiRankedItem *)b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    return (x->index < y->index) ? -1 : (x->index > y->index ? 1 : 0);
}

LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_open(b_lean_obj_arg ltei_path) {
    const char *lp = lean_string_cstr(ltei_path);
    if (strlen(lp) + 1 != lean_string_size(ltei_path))
        return linfer_err("qwen3 tei open: NUL in path", EINVAL);
    pthread_mutex_lock(&g_qwen3_tei_open_mu);
    if (g_qwen3_tei != NULL) {
        pthread_mutex_unlock(&g_qwen3_tei_open_mu);
        return linfer_err("qwen3 tei session already open", EBUSY);
    }
    int rc = linfer_qwen3_tei_open(&g_qwen3_tei, lp);
    pthread_mutex_unlock(&g_qwen3_tei_open_mu);
    return rc ? linfer_err("qwen3 tei open", rc) : lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_close(uint32_t tag) {
    (void)tag;
    pthread_mutex_lock(&g_qwen3_tei_open_mu);
    if (g_qwen3_tei != NULL) {
        linfer_qwen3_tei_close(g_qwen3_tei);
        g_qwen3_tei = NULL;
    }
    pthread_mutex_unlock(&g_qwen3_tei_open_mu);
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_rerank(
    b_lean_obj_arg query, b_lean_obj_arg instruction, b_lean_obj_arg docs_packed,
    uint32_t max_len, uint32_t raw_scores, uint32_t return_text, uint32_t top_n
) {
    if (!g_qwen3_tei) return linfer_err("qwen3 tei not open", EINVAL);
    if (!lean_is_sarray(docs_packed)) return linfer_err("qwen3 tei docs_packed is not ByteArray", EINVAL);
    const char *qp = lean_string_cstr(query);
    size_t qlen = lean_string_size(query) > 0 ? lean_string_size(query) - 1u : 0u;
    const char *ip = lean_string_cstr(instruction);
    size_t ilen = lean_string_size(instruction) > 0 ? lean_string_size(instruction) - 1u : 0u;

    const char **docs = NULL;
    size_t *dlens = NULL;
    int n_docs = 0;
    int rc = tei_unpack_docs(lean_sarray_cptr(docs_packed), lean_sarray_size(docs_packed), &docs, &dlens, &n_docs);
    if (rc != 0) return linfer_err("qwen3 tei unpack docs", rc);
    if (n_docs == 0) {
        lean_object *empty_out = lean_alloc_sarray(1, 2u, 2u);
        memcpy(lean_sarray_cptr(empty_out), "[]", 2u);
        return lean_io_result_mk_ok(empty_out);
    }

    float *scores = (float *)malloc((size_t)n_docs * sizeof(float));
    TeiRankedItem *items = (TeiRankedItem *)malloc((size_t)n_docs * sizeof(TeiRankedItem));
    if (!scores || !items) {
        free(scores); free(items); free((void *)docs); free(dlens);
        return linfer_err("qwen3 tei rerank alloc", ENOMEM);
    }
    int tot_toks = 0;
    rc = linfer_qwen3_tei_rerank(
        g_qwen3_tei, qp, qlen, ilen > 0 ? ip : NULL, ilen,
        docs, dlens, n_docs, (int)max_len, raw_scores != 0 ? 1 : 0, scores, &tot_toks
    );
    if (rc != 0) {
        free(scores); free(items); free((void *)docs); free(dlens);
        return linfer_err("qwen3 tei rerank", rc);
    }
    for (int i = 0; i < n_docs; ++i) {
        items[i].index = i;
        items[i].score = isfinite(scores[i]) ? scores[i] : 0.0f;
    }
    qsort(items, (size_t)n_docs, sizeof(TeiRankedItem), tei_cmp_ranked_desc);
    int limit = (top_n > 0u && (int)top_n < n_docs) ? (int)top_n : n_docs;

    TeiStrBuf sb = { NULL, 0u, 0u, 0 };
    tei_sb_char(&sb, '[');
    char hdr_buf[64];
    for (int i = 0; i < limit; ++i) {
        if (i > 0) tei_sb_char(&sb, ',');
        int idx = items[i].index;
        int hn = snprintf(hdr_buf, sizeof(hdr_buf), "{\"index\":%d,\"score\":", idx);
        if (hn > 0) tei_sb_append(&sb, hdr_buf, (size_t)hn);
        tei_sb_float(&sb, items[i].score);
        if (return_text != 0) {
            tei_sb_cstr(&sb, ",\"text\":\"");
            tei_sb_json_escaped(&sb, docs[idx], dlens[idx]);
            tei_sb_char(&sb, '"');
        }
        tei_sb_char(&sb, '}');
    }
    tei_sb_char(&sb, ']');
    free(scores); free(items); free((void *)docs); free(dlens);
    if (sb.oom || !sb.data) { free(sb.data); return linfer_err("qwen3 tei rerank json oom", ENOMEM); }
    lean_object *out = lean_alloc_sarray(1, sb.len, sb.len);
    memcpy(lean_sarray_cptr(out), sb.data, sb.len);
    free(sb.data);
    return lean_io_result_mk_ok(out);
}

LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_embed(
    b_lean_obj_arg docs_packed, b_lean_obj_arg model_name,
    uint32_t max_len, uint32_t normalize, uint32_t out_format
) {
    if (!g_qwen3_tei) return linfer_err("qwen3 tei not open", EINVAL);
    if (!lean_is_sarray(docs_packed)) return linfer_err("qwen3 tei docs_packed is not ByteArray", EINVAL);
    const char *mname = lean_string_cstr(model_name);
    size_t mlen = lean_string_size(model_name) > 0 ? lean_string_size(model_name) - 1u : 0u;

    const char **docs = NULL;
    size_t *dlens = NULL;
    int n_docs = 0;
    int rc = tei_unpack_docs(lean_sarray_cptr(docs_packed), lean_sarray_size(docs_packed), &docs, &dlens, &n_docs);
    if (rc != 0) return linfer_err("qwen3 tei unpack embed docs", rc);
    if (n_docs <= 0) {
        free((void *)docs); free(dlens);
        return linfer_err("qwen3 tei embed requires at least 1 input", EINVAL);
    }

    float *embs = (float *)malloc((size_t)n_docs * LTEI_H * sizeof(float));
    if (!embs) {
        free((void *)docs); free(dlens);
        return linfer_err("qwen3 tei embed alloc", ENOMEM);
    }
    int tot_toks = 0;
    rc = linfer_qwen3_tei_embed(
        g_qwen3_tei, docs, dlens, n_docs,
        (int)max_len, normalize != 0 ? 1 : 0, embs, &tot_toks
    );
    free((void *)docs);
    free(dlens);
    if (rc != 0) {
        free(embs);
        return linfer_err("qwen3 tei embed", rc);
    }

    TeiStrBuf sb = { NULL, 0u, 0u, 0 };
    if (out_format == 2u) {
        // TEI `/embed` wire format: `[[f0, f1, ...], ...]`
        tei_sb_reserve(&sb, (size_t)n_docs * LTEI_H * 12u + 32u);
        tei_sb_char(&sb, '[');
        for (int i = 0; i < n_docs; ++i) {
            if (i > 0) tei_sb_char(&sb, ',');
            tei_sb_char(&sb, '[');
            const float *row = embs + (size_t)i * LTEI_H;
            for (int d = 0; d < LTEI_H; ++d) {
                if (d > 0) tei_sb_char(&sb, ',');
                tei_sb_float(&sb, row[d]);
            }
            tei_sb_char(&sb, ']');
        }
        tei_sb_char(&sb, ']');
    } else {
        // OpenAI `/v1/embeddings` wire format (out_format == 0 -> float array, out_format == 1 -> base64)
        tei_sb_reserve(&sb, (size_t)n_docs * (out_format == 1u ? 5600u : LTEI_H * 12u) + 256u);
        tei_sb_cstr(&sb, "{\"object\":\"list\",\"data\":[");
        char idx_buf[80];
        for (int i = 0; i < n_docs; ++i) {
            if (i > 0) tei_sb_char(&sb, ',');
            const float *row = embs + (size_t)i * LTEI_H;
            if (out_format == 1u) {
                int hn = snprintf(idx_buf, sizeof(idx_buf), "{\"object\":\"embedding\",\"index\":%d,\"embedding\":\"", i);
                if (hn > 0) tei_sb_append(&sb, idx_buf, (size_t)hn);
                tei_sb_base64(&sb, (const uint8_t *)row, (size_t)LTEI_H * sizeof(float));
                tei_sb_cstr(&sb, "\"}");
            } else {
                int hn = snprintf(idx_buf, sizeof(idx_buf), "{\"object\":\"embedding\",\"index\":%d,\"embedding\":[", i);
                if (hn > 0) tei_sb_append(&sb, idx_buf, (size_t)hn);
                for (int d = 0; d < LTEI_H; ++d) {
                    if (d > 0) tei_sb_char(&sb, ',');
                    tei_sb_float(&sb, row[d]);
                }
                tei_sb_cstr(&sb, "]}");
            }
        }
        tei_sb_cstr(&sb, "],\"model\":\"");
        if (mlen > 0) tei_sb_json_escaped(&sb, mname, mlen);
        else tei_sb_cstr(&sb, "Qwen/Qwen3-Embedding-0.6B");
        char usage_buf[128];
        int un = snprintf(usage_buf, sizeof(usage_buf), "\",\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d}}", tot_toks, tot_toks);
        if (un > 0) tei_sb_append(&sb, usage_buf, (size_t)un);
    }
    free(embs);
    if (sb.oom || !sb.data) { free(sb.data); return linfer_err("qwen3 tei embed json oom", ENOMEM); }
    lean_object *out = lean_alloc_sarray(1, sb.len, sb.len);
    memcpy(lean_sarray_cptr(out), sb.data, sb.len);
    free(sb.data);
    return lean_io_result_mk_ok(out);
}
#else
LEAN_EXPORT lean_obj_res linfer_cohere_asr_session_open(b_lean_obj_arg path) { (void)path; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_cohere_asr_session_close(uint32_t tag) { (void)tag; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_cohere_asr_session_transcribe(b_lean_obj_arg audio, b_lean_obj_arg lang, uint32_t clean_mode, uint32_t want_words, uint32_t stream_fd) { (void)audio; (void)lang; (void)clean_mode; (void)want_words; (void)stream_fd; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_open(b_lean_obj_arg locr_path, b_lean_obj_arg vit_path, b_lean_obj_arg lora_path) { (void)locr_path; (void)vit_path; (void)lora_path; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_close(uint32_t tag) { (void)tag; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_reload_lora(b_lean_obj_arg lora_path, uint32_t force) { (void)lora_path; (void)force; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_run(b_lean_obj_arg img, uint32_t max_tokens, uint32_t max_edge, b_lean_obj_arg lora_override, uint32_t stream_fd) { (void)img; (void)max_tokens; (void)max_edge; (void)lora_override; (void)stream_fd; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_open(b_lean_obj_arg ltei_path) { (void)ltei_path; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_close(uint32_t tag) { (void)tag; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_rerank(b_lean_obj_arg query, b_lean_obj_arg instruction, b_lean_obj_arg docs_packed, uint32_t max_len, uint32_t raw_scores, uint32_t return_text, uint32_t top_n) { (void)query; (void)instruction; (void)docs_packed; (void)max_len; (void)raw_scores; (void)return_text; (void)top_n; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_embed(b_lean_obj_arg docs_packed, b_lean_obj_arg model_name, uint32_t max_len, uint32_t normalize, uint32_t out_format) { (void)docs_packed; (void)model_name; (void)max_len; (void)normalize; (void)out_format; return linfer_err("built without CUDA (-KlinferCuda=1)", ENOTSUP); }
#endif
#else
static lean_obj_res resident_absent(void) { return linfer_err("built without a resident engine (-KlinferCuda=1, -KlinferVulkan=1)", ENOTSUP); }
LEAN_EXPORT lean_obj_res linfer_resident_session_open(b_lean_obj_arg model, b_lean_obj_arg engram, b_lean_obj_arg rope) { (void)model; (void)engram; (void)rope; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_close(uint32_t tag) { (void)tag; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_prefill(b_lean_obj_arg tokens, uint32_t mtp) { (void)tokens; (void)mtp; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_prefill_mm(b_lean_obj_arg tokens, b_lean_obj_arg images, uint32_t mtp) { (void)tokens; (void)images; (void)mtp; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_draft(uint32_t token) { (void)token; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_verify(b_lean_obj_arg tokens, uint32_t logits) { (void)tokens; (void)logits; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_accept(uint32_t n) { (void)n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_set_alpha(uint32_t alpha_bits) { (void)alpha_bits; return lean_io_result_mk_ok(lean_box(0)); }
LEAN_EXPORT lean_obj_res linfer_resident_session_chats(uint32_t n) { (void)n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_take(uint32_t n) { (void)n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_release(uint32_t n) { (void)n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_crowded(uint32_t n) { (void)n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_reused(uint32_t n) { (void)n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_top(uint32_t n) { (void)n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_move(uint32_t n) { (void)n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_drop(uint32_t n) { (void)n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_step(uint32_t slot, uint32_t tok, uint32_t width) { (void)slot; (void)tok; (void)width; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_resident_session_keep(uint32_t slot, uint32_t n) { (void)slot; (void)n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_cohere_asr_session_open(b_lean_obj_arg path) { (void)path; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_cohere_asr_session_close(uint32_t tag) { (void)tag; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_cohere_asr_session_transcribe(b_lean_obj_arg audio, b_lean_obj_arg lang, uint32_t clean_mode, uint32_t want_words, uint32_t stream_fd) { (void)audio; (void)lang; (void)clean_mode; (void)want_words; (void)stream_fd; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_open(b_lean_obj_arg locr_path, b_lean_obj_arg vit_path, b_lean_obj_arg lora_path) { (void)locr_path; (void)vit_path; (void)lora_path; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_close(uint32_t tag) { (void)tag; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_reload_lora(b_lean_obj_arg lora_path, uint32_t force) { (void)lora_path; (void)force; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_qwen35_ocr_session_run(b_lean_obj_arg img, uint32_t max_tokens, uint32_t max_edge, b_lean_obj_arg lora_override, uint32_t stream_fd) { (void)img; (void)max_tokens; (void)max_edge; (void)lora_override; (void)stream_fd; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_open(b_lean_obj_arg ltei_path) { (void)ltei_path; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_close(uint32_t tag) { (void)tag; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_rerank(b_lean_obj_arg query, b_lean_obj_arg instruction, b_lean_obj_arg docs_packed, uint32_t max_len, uint32_t raw_scores, uint32_t return_text, uint32_t top_n) { (void)query; (void)instruction; (void)docs_packed; (void)max_len; (void)raw_scores; (void)return_text; (void)top_n; return resident_absent(); }
LEAN_EXPORT lean_obj_res linfer_qwen3_tei_session_embed(b_lean_obj_arg docs_packed, b_lean_obj_arg model_name, uint32_t max_len, uint32_t normalize, uint32_t out_format) { (void)docs_packed; (void)model_name; (void)max_len; (void)normalize; (void)out_format; return resident_absent(); }
#endif
