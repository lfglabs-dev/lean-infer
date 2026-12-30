#ifndef LINFER_VULKAN_RESIDENT_H
#define LINFER_VULKAN_RESIDENT_H
// Qwen4-35B-A3B + Engram + MTP on one Vulkan device that shares memory with the CPU (Adreno).
// Contract: SPEC_CARDS/VULKAN_RESIDENT.md. Kernels: vulkan/resident.comp, compiled and embedded by vulkan/embed.py.
// Dense weights, caches and states stay in GPU buffers. Experts, embedding rows and Engram pages are read from flash;
// the CPU routes, so a step is one submission per layer. A failed driver call ends the session.
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>
#include <linfer_resident_spv.h>
#include "guard.h"
#include "pager.h"

enum { VH = 2048, VHC = 4, VHW = 8192, VNE = 256, VTK = 8, VEI = 512, VLAYERS = 40, VVOCAB = 248320, VCHUNK = 32, VSTEP = 8, VMAXPOS = 2048, VRING = 64, VPEND = 16, VPU = 260,
       VDRAFT = 65536, VPAD = 248044,
       VBANKS = 16, VBANK = 1 << 27, VDRAFTX = 32, VNEXT = 6, // expert buffers, their largest size, slots of the drafter's experts when their width differs; guesses per token for the layer after next
       VPIECE = 496 * 135168, VPIECES = 32, VST = 4288, // VST: bytes of a split tile    // dense weights: buffers of 496 tile rows of the output matrix
       VEROW = 69632, VEBUF = VEROW + 4096,    // one tile row of the embedding, read with its page misalignment
       VTIMEOUT_MS = 60000, VMIN_MIB = 384, VMAX_MIB = 2047, VPROGS = 48 };
#define VNONE (~0u)
enum VKernel { VP_QUANT, VP_HNORM, VP_SILUQ, VP_HMIX, VP_SWIGLU, VP_INJECT, VP_DELTA, VP_KV, VP_ATTN, VP_EXPERT2, VP_EXPERT3, VP_MOEOUT, VP_LOADH, VP_PLEGATE, VP_PLEOUT, VP_BCAST, VP_ARGMAX, VP_COPY, VP_HPREP, VP_HTHR, VP_HLIST, VP_HEXACT, VP_HPICK,
               VP_GEMM, VP_SPLIT = VP_GEMM + 30, VP_HSCAN = VP_SPLIT + 20, VP_KERNELS = VP_HSCAN + 5 };
_Static_assert(sizeof linfer_resident_spv / sizeof *linfer_resident_spv == VP_KERNELS, "vulkan/embed.py order");

#define VDEVICE(X) X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceFeatures2) X(vkEnumerateDeviceExtensionProperties) \
    X(vkCreateDevice) X(vkDestroyDevice) X(vkDeviceWaitIdle) X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) \
    X(vkQueueBindSparse) X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) \
    X(vkDestroyPipeline) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkFreeCommandBuffers) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdDispatchIndirect) X(vkCmdPipelineBarrier) X(vkCmdSetEvent) X(vkCreateFence) X(vkDestroyFence) \
    X(vkResetFences) X(vkWaitForFences) X(vkQueueSubmit) X(vkQueueWaitIdle) X(vkCreateEvent) X(vkDestroyEvent) X(vkGetEventStatus) X(vkResetEvent) X(vkSetEvent) X(vkCmdWaitEvents)

typedef struct { VkBuffer b; uint8_t *p; uint64_t n; } VBuf;
typedef struct { char name[65]; int fmt, had, rows, cols; uint64_t off, bytes; uint32_t w; int split; } VTensor; // w: place among the dense weights, in 16-byte units
typedef struct { uint32_t w; int rows, groups, bits, split; } VMat; // split: 1 all eight bits, 2 only the high four
typedef struct { uint32_t norm; VMat down, up, inj; int has; } VHyper;
typedef struct { VHyper a, m; int sa; VMat qkv, z, da, db, out, q, k, v, o, gate, shg, shu, shd, shw; uint32_t cw, alog, dtb, dn, qn, kn; int xb; uint64_t gu, ex;
                 VBuf st; VkDescriptorSet set; uint32_t K, V, cv, rec, pend; } VLayer; // st: what the layer keeps between steps
typedef struct { int key, n; VkCommandBuffer c[VLAYERS + 1]; } VProg;
enum { VO_BUFFER, VO_MEMORY, VO_SETS, VO_LAYOUT, VO_PIPELINE, VO_POOL, VO_COMMANDS, VO_FENCE, VO_EVENT };

typedef struct LinferVulkan {
    void *lib; VkInstance in; VkPhysicalDevice pd; VkDevice dv; VkQueue qu; VkPhysicalDeviceMemoryProperties mp; PFN_vkMapMemory2KHR vkMapMemory2KHR;
#define X(n) PFN_##n n;
    VDEVICE(X)
#undef X
    char err[160]; const char *bad; // first driver, file or guard error, ends the session; why the last request was refused
    int lost, sparse;               // the GPU did not answer or reads never finished, so memory is kept; buffers made of 2 MiB memories
    struct { int kind; uint64_t h; } *own; int nown, cown; struct { void *p; size_t n; } maps[VPIECES + VBANKS + VLAYERS + 8]; int nmaps;
    VkDescriptorSetLayout dsl[2]; VkPipelineLayout pl; VkPipeline k[VP_KERNELS]; VkDescriptorPool pool; VkDescriptorSet ws[VPIECES]; VkCommandPool cp; VkFence fence; VkEvent ev, pe;
    int ahead, held; VkEvent go[VLAYERS]; // queue-ahead (opt-in): layer l + 1 is submitted early and waits for go[l]; held: such layers may be waiting
    int guess, want[2 * VSTEP * VTK], nwant, iwant; // prefetch (opt-in): read experts that the next two layers probably need; the wanted ones, most urgent first
    VkCommandBuffer cb; VkDeviceSize indirect; int curw; const VLayer *curl; VProg prog[VPROGS], tmp; int nprog; long dispatches, submits;
    VTensor *t; int nt, mfd, efd, next_tensor, next_split, load_failed; VBuf W[VPIECES], S, Hb, E[VBANKS]; uint64_t wused[VPIECES]; float *hf; uint32_t *hi; uint8_t *pages; uint64_t emb; int emb_had;
    VPager io; uint64_t mult[3], vs[16], vo[16], erow[VCHUNK][16];
    VLayer l[VLAYERS + 1]; int xb_max, xb_mix; VHyper fin, mix; VMat head, pk, pv, fce, fch; uint32_t pnk, pnq, pnc, pcw, nemb, nhid;
    uint32_t hy, nr, dn, up, inj, bufA, bufZ, b32a, b32b, br, att, exg, exo, shg, shu, sho, shw, lg, gv, kp, vp, qnm, knm, plecv, mhy, emb1, embp, qn4, qs, qpl, qr, qe, qsh, qo, qh, hnrm, hbest, hwin, hthr, hlist, hargs; struct { uint32_t nr, qn, dn, qs, up, qp; } g[2]; // floats in S; g: router path of a guess
    uint32_t h_emb, h_memb, h_ple, h_rl, h_sel, h_wt, h_out, h_trig, h_gl; uint64_t sused, hused;                                                                          // floats in Hb
    int32_t hist[VMAXPOS]; int len, verified, pbase, npend, hpos, hoff, hcount, chain, mtpos; // as in cuda/resident.h
    VGuard guard; int guarded, loading, quit, watching; const char *feed; char feed_path[256]; const char *stop; pthread_mutex_t mu; pthread_t watcher; // mu: held by every call that uses the GPU
} LinferVulkan;

__attribute__((format(printf, 2, 3))) static inline int v_fail(LinferVulkan *r, const char *f, ...) { va_list a; if (!r->err[0]) { va_start(a, f); vsnprintf(r->err, sizeof r->err, f, a); va_end(a); } return EIO; }
#define VKC(call) do { if (!r->err[0]) { VkResult e_ = r->call; if (e_) v_fail(r, "%.60s: Vulkan error %d", #call, (int)e_); } } while (0)
#define V_INFO(T, ...) &(Vk##T){ VK_STRUCTURE_TYPE_##__VA_ARGS__ }
static inline void v_own(LinferVulkan *r, int kind, uint64_t h) {
    if (r->nown == r->cown) { int c = r->cown ? 2 * r->cown : 1024; void *p = realloc(r->own, c * sizeof *r->own); if (!p) { v_fail(r, "out of memory"); return; } r->own = p; r->cown = c; }
    r->own[r->nown].kind = kind; r->own[r->nown++].h = h;
}
static inline void v_check_stop(LinferVulkan *r) { const char *s = __atomic_load_n(&r->stop, __ATOMIC_ACQUIRE); if (s) v_fail(r, "%s; the GPU memory was given back", s); }

// Give everything back. Reads into GPU memory finish first. A GPU that does not answer, or a read that never finishes, keeps the memory until the process ends.
static inline void v_release(LinferVulkan *r) {
    v_drain(&r->io); if (r->io.inflight > 0) r->lost = 1;
    if (r->dv && r->held && !r->lost) {
        for (int l = 0; l < VLAYERS; ++l) if (r->vkSetEvent(r->dv, r->go[l])) r->lost = 1; // a waiting layer must run out, or the queue never empties
        if (!r->lost) r->held = 0;
    }
    if (r->dv && !r->lost && r->vkDeviceWaitIdle(r->dv)) r->lost = 1;
    if (r->dv && !r->lost) {
        while (r->nown) { uint64_t h = r->own[--r->nown].h;
            switch (r->own[r->nown].kind) {
#define X(id, fn, type) case id: r->fn(r->dv, (type)h, NULL); break;
                X(VO_BUFFER, vkDestroyBuffer, VkBuffer) X(VO_MEMORY, vkFreeMemory, VkDeviceMemory) X(VO_SETS, vkDestroyDescriptorSetLayout, VkDescriptorSetLayout) X(VO_LAYOUT, vkDestroyPipelineLayout, VkPipelineLayout)
                X(VO_PIPELINE, vkDestroyPipeline, VkPipeline) X(VO_POOL, vkDestroyDescriptorPool, VkDescriptorPool) X(VO_COMMANDS, vkDestroyCommandPool, VkCommandPool) X(VO_FENCE, vkDestroyFence, VkFence) X(VO_EVENT, vkDestroyEvent, VkEvent)
#undef X
            } }
        r->vkDestroyDevice(r->dv, NULL); r->dv = NULL;
        while (r->nmaps) { --r->nmaps; munmap(r->maps[r->nmaps].p, r->maps[r->nmaps].n); }
    }
    if (r->in && !r->lost) { r->vkDestroyInstance(r->in, NULL); r->in = NULL; }
    if (r->io.inflight <= 0) { v_pager_close(&r->io); free(r->pages); r->pages = NULL; }
    free(r->t); r->t = NULL; r->nt = 0;
    if (r->mfd >= 0) close(r->mfd);
    if (r->efd >= 0) close(r->efd);
    r->mfd = r->efd = -1; r->len = r->verified = 0;
}
static inline void *v_watch(void *p) { // the guard: marks the session and frees it, at once or after the running call, which sees `stop` before its next submission
    LinferVulkan *r = p;
    while (!__atomic_load_n(&r->quit, __ATOMIC_ACQUIRE)) {
        usleep(200000); const char *why = v_guard_sample(&r->guard, __atomic_load_n(&r->loading, __ATOMIC_ACQUIRE)); if (!why) continue;
        __atomic_store_n(&r->stop, why, __ATOMIC_RELEASE);
        pthread_mutex_lock(&r->mu); v_check_stop(r); v_release(r); pthread_mutex_unlock(&r->mu); break;
    }
    return NULL;
}
static inline int linfer_vulkan_close(LinferVulkan *r) {
    if (!r) return 0;
    __atomic_store_n(&r->quit, 1, __ATOMIC_RELEASE); if (r->watching) pthread_join(r->watcher, NULL);
    v_release(r); int lost = r->lost; if (r->lib && !lost) dlclose(r->lib);
    pthread_mutex_destroy(&r->mu); free(r->own); free(r); return lost ? EIO : 0;
}
static inline int v_leave(LinferVulkan *r) { int e = r->err[0] ? EIO : 0; if (e) v_release(r); pthread_mutex_unlock(&r->mu); return e; }
static inline void linfer_vulkan_why(LinferVulkan *r, char *out, size_t n) { // copies: the guard may write `err` at any time
    pthread_mutex_lock(&r->mu); snprintf(out, n, "%s", r->err[0] ? r->err : r->bad ? r->bad : "invalid argument"); pthread_mutex_unlock(&r->mu);
}
static inline int v_lock(LinferVulkan *r) { pthread_mutex_lock(&r->mu); v_check_stop(r); return r->err[0] != 0; }

// --- device -----------------------------------------------------------------------------------------
static inline int v_device(LinferVulkan *r, PFN_vkGetInstanceProcAddr gi) {
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)gi(NULL, "vkCreateInstance"); if (!create) return v_fail(r, "the Vulkan driver has no vkCreateInstance");
    const VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "linfer", .apiVersion = VK_API_VERSION_1_3 }; VkResult e = create(V_INFO(InstanceCreateInfo, INSTANCE_CREATE_INFO, .pApplicationInfo = &app), NULL, &r->in);
    if (e) { r->in = NULL; return v_fail(r, "vkCreateInstance: Vulkan error %d", (int)e); }
#define X(n) if (!(r->n = (PFN_##n)gi(r->in, #n))) { v_fail(r, "the Vulkan driver lacks %s", #n); if (!r->vkDestroyInstance) r->in = NULL; return EIO; }
    VDEVICE(X)
#undef X
    uint32_t n = 1; e = r->vkEnumeratePhysicalDevices(r->in, &n, &r->pd); if ((e && e != VK_INCOMPLETE) || !n) return v_fail(r, "no Vulkan device");
    VkPhysicalDeviceProperties pr; r->vkGetPhysicalDeviceProperties(r->pd, &pr); r->vkGetPhysicalDeviceMemoryProperties(r->pd, &r->mp);
    if (pr.apiVersion < VK_API_VERSION_1_3) return v_fail(r, "%.60s: Vulkan 1.3 is required", pr.deviceName);
    if (pr.limits.maxPerStageDescriptorStorageBuffers < 22 || pr.limits.maxComputeWorkGroupInvocations < 512 || pr.limits.maxComputeSharedMemorySize < 16384 || pr.limits.maxStorageBufferRange < 1u << 27
        || pr.limits.maxComputeWorkGroupSize[0] < 512 || pr.limits.maxComputeWorkGroupSize[1] < 32) return v_fail(r, "%.60s: compute limits are too low", pr.deviceName);
    n = 1; VkQueueFamilyProperties qf = { 0 }; r->vkGetPhysicalDeviceQueueFamilyProperties(r->pd, &n, &qf); if (!n || !(qf.queueFlags & VK_QUEUE_COMPUTE_BIT)) return v_fail(r, "%.60s: queue family 0 has no compute queue", pr.deviceName);
    if (r->ahead) { // outside the Vulkan rules (VUID-vkSetEvent-event-09543), so only for the driver whose implementation is known: it polls memory
        VkPhysicalDeviceDriverProperties d = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES }; VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &d };
        r->vkGetPhysicalDeviceProperties2(r->pd, &p2); if (d.driverID != VK_DRIVER_ID_MESA_TURNIP) return v_fail(r, "queue-ahead works only on Mesa's Adreno driver"); }
    uint32_t ne = 0; VKC(vkEnumerateDeviceExtensionProperties(r->pd, NULL, &ne, NULL)); VkExtensionProperties *x = calloc(ne + 1, sizeof *x); int have = 0; if (!x) return v_fail(r, "out of memory");
    VKC(vkEnumerateDeviceExtensionProperties(r->pd, NULL, &ne, x)); for (uint32_t i = 0; i < ne; ++i) { if (!strcmp(x[i].extensionName, "VK_KHR_map_memory2")) have |= 1; if (!strcmp(x[i].extensionName, "VK_EXT_map_memory_placed")) have |= 2; }
    free(x); if (r->err[0]) return EIO;
    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT fm = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT, 0, 0, 0, 0 };
    VkPhysicalDeviceVulkan13Features f3 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = have == 3 ? &fm : NULL }; VkPhysicalDeviceFeatures2 ff = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f3 };
    r->vkGetPhysicalDeviceFeatures2(r->pd, &ff); if (!f3.shaderIntegerDotProduct || !ff.features.shaderStorageBufferArrayDynamicIndexing) return v_fail(r, "%.60s: no integer dot product or dynamic buffer indexing", pr.deviceName);
    r->sparse = have == 3 && fm.memoryMapPlaced && ff.features.sparseBinding && (qf.queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);
    if (r->sparse) { // memories are placed at addresses from mmap, which are aligned to a page
        VkPhysicalDeviceMapMemoryPlacedPropertiesEXT d = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT }; VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &d };
        r->vkGetPhysicalDeviceProperties2(r->pd, &p2); r->sparse = d.minPlacedMemoryMapAlignment <= (VkDeviceSize)sysconf(_SC_PAGESIZE); }
    if (r->sparse && !(r->vkMapMemory2KHR = (PFN_vkMapMemory2KHR)gi(r->in, "vkMapMemory2KHR"))) return v_fail(r, "the Vulkan driver lacks vkMapMemory2KHR");
    memset(&ff.features, 0, sizeof ff.features); ff.features.shaderStorageBufferArrayDynamicIndexing = 1; ff.features.sparseBinding = r->sparse; void *next = f3.pNext; memset(&f3, 0, sizeof f3); f3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES; f3.pNext = r->sparse ? next : NULL; f3.shaderIntegerDotProduct = 1;
    fm.memoryMapRangePlaced = fm.memoryUnmapReserve = 0; const char *ext[] = { "VK_KHR_map_memory2", "VK_EXT_map_memory_placed" }; float one = 1;
    VkDeviceQueueCreateInfo qi = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &one };
    VkDevice dv = NULL; VKC(vkCreateDevice(r->pd, V_INFO(DeviceCreateInfo, DEVICE_CREATE_INFO, .pNext = &ff, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .enabledExtensionCount = r->sparse ? 2 : 0, .ppEnabledExtensionNames = ext), NULL, &dv)); if (r->err[0]) return EIO;
    r->dv = dv; r->vkGetDeviceQueue(dv, 0, 0, &r->qu);
    for (int s = 0; s < 2; ++s) { // set 0: weights, 16 expert buffers, scratch, host, scratch again; set 1: one layer's state, twice
        VkDescriptorSetLayoutBinding b[5]; for (int i = 0; i < 5; ++i) b[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, !s && i == 1 ? VBANKS : 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
        VKC(vkCreateDescriptorSetLayout(dv, V_INFO(DescriptorSetLayoutCreateInfo, DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = s ? 2 : 5, .pBindings = b), NULL, &r->dsl[s])); if (!r->err[0]) v_own(r, VO_SETS, (uint64_t)r->dsl[s]); }
    VkPushConstantRange pc = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 80 }; VKC(vkCreatePipelineLayout(dv, V_INFO(PipelineLayoutCreateInfo, PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 2, .pSetLayouts = r->dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pc), NULL, &r->pl)); if (!r->err[0]) v_own(r, VO_LAYOUT, (uint64_t)r->pl);
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 20 * VPIECES + 2 * (VLAYERS + 1) }; VKC(vkCreateDescriptorPool(dv, V_INFO(DescriptorPoolCreateInfo, DESCRIPTOR_POOL_CREATE_INFO, .maxSets = VPIECES + VLAYERS + 1, .poolSizeCount = 1, .pPoolSizes = &ps), NULL, &r->pool)); if (!r->err[0]) v_own(r, VO_POOL, (uint64_t)r->pool);
    for (int i = 0; i < VPIECES + VLAYERS + 1; ++i) VKC(vkAllocateDescriptorSets(dv, V_INFO(DescriptorSetAllocateInfo, DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = r->pool, .descriptorSetCount = 1, .pSetLayouts = &r->dsl[i >= VPIECES]), i < VPIECES ? &r->ws[i] : &r->l[i - VPIECES].set));
    VKC(vkCreateCommandPool(dv, V_INFO(CommandPoolCreateInfo, COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = 0), NULL, &r->cp)); if (!r->err[0]) v_own(r, VO_COMMANDS, (uint64_t)r->cp);
    VKC(vkCreateFence(dv, V_INFO(FenceCreateInfo, FENCE_CREATE_INFO, .flags = 0), NULL, &r->fence)); if (!r->err[0]) v_own(r, VO_FENCE, (uint64_t)r->fence);
    VKC(vkCreateEvent(dv, V_INFO(EventCreateInfo, EVENT_CREATE_INFO, .flags = 0), NULL, &r->ev)); if (!r->err[0]) v_own(r, VO_EVENT, (uint64_t)r->ev);
    if (r->guess) { VKC(vkCreateEvent(dv, V_INFO(EventCreateInfo, EVENT_CREATE_INFO, .flags = 0), NULL, &r->pe)); if (!r->err[0]) v_own(r, VO_EVENT, (uint64_t)r->pe); }
    for (int l = 0; l < VLAYERS && r->ahead; ++l) { VKC(vkCreateEvent(dv, V_INFO(EventCreateInfo, EVENT_CREATE_INFO, .flags = 0), NULL, &r->go[l])); if (!r->err[0]) v_own(r, VO_EVENT, (uint64_t)r->go[l]); }
    return r->err[0] ? EIO : 0;
}
static inline int v_pipelines(LinferVulkan *r) {
    for (int i = 0; i < VP_KERNELS && !r->err[0]; ++i) {
        VkShaderModule sm; VKC(vkCreateShaderModule(r->dv, V_INFO(ShaderModuleCreateInfo, SHADER_MODULE_CREATE_INFO, .codeSize = linfer_resident_spv[i].bytes, .pCode = linfer_resident_spv[i].code), NULL, &sm)); if (r->err[0]) break;
        VkComputePipelineCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" }, .layout = r->pl };
        VKC(vkCreateComputePipelines(r->dv, VK_NULL_HANDLE, 1, &ci, NULL, &r->k[i])); r->vkDestroyShaderModule(r->dv, sm, NULL); if (!r->err[0]) v_own(r, VO_PIPELINE, (uint64_t)r->k[i]);
    }
    return r->err[0] ? EIO : 0;
}
// A buffer the CPU can address. The kernel wants the page table of each GPU memory in one block; many small memories avoid
// a compaction pass that stalls every process, so where the driver can, a buffer is made of 2 MiB memories at adjacent addresses.
static inline VBuf v_buffer(LinferVulkan *r, uint64_t n, int cached) {
    enum { PC = 2 << 20 }; VBuf z = { 0, NULL, n }, bad = { 0, NULL, 0 }; VkMemoryRequirements mr; int ty = -1; v_check_stop(r);
    VKC(vkCreateBuffer(r->dv, V_INFO(BufferCreateInfo, BUFFER_CREATE_INFO, .flags = r->sparse ? VK_BUFFER_CREATE_SPARSE_BINDING_BIT : 0, .size = n, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT), NULL, &z.b)); if (r->err[0]) return bad;
    v_own(r, VO_BUFFER, (uint64_t)z.b); r->vkGetBufferMemoryRequirements(r->dv, z.b, &mr);
    for (int want = 1; want >= 0 && ty < 0; --want) for (uint32_t i = 0; i < r->mp.memoryTypeCount && ty < 0; ++i) { // visible and coherent; cached or not as asked, else either
        VkMemoryPropertyFlags f = r->mp.memoryTypes[i].propertyFlags; if ((mr.memoryTypeBits >> i & 1) && (f & 6) == 6 && (!want || !!(f & 8) == cached)) ty = (int)i; }
    if (ty < 0 || (r->sparse && PC % mr.alignment)) { v_fail(r, "no memory type that the CPU can address"); return bad; }
    if (!r->sparse) {
        VkDeviceMemory m; void *p = NULL; VKC(vkAllocateMemory(r->dv, V_INFO(MemoryAllocateInfo, MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = (uint32_t)ty), NULL, &m)); if (r->err[0]) return bad;
        v_own(r, VO_MEMORY, (uint64_t)m); VKC(vkBindBufferMemory(r->dv, z.b, m, 0)); VKC(vkMapMemory(r->dv, m, 0, VK_WHOLE_SIZE, 0, &p)); z.p = p; return r->err[0] ? bad : z;
    }
    uint32_t np = (uint32_t)((mr.size + PC - 1) / PC); VkSparseMemoryBind *sb = calloc(np, sizeof *sb); void *at = mmap(NULL, (size_t)np * PC, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (!sb || at == MAP_FAILED || r->nmaps == (int)(sizeof r->maps / sizeof *r->maps)) { v_fail(r, "out of address space"); free(sb); if (at != MAP_FAILED) munmap(at, (size_t)np * PC); return bad; }
    r->maps[r->nmaps].p = z.p = at; r->maps[r->nmaps++].n = (size_t)np * PC;
    for (uint32_t i = 0; i < np && !r->err[0]; ++i) {
        uint64_t k = mr.size - (uint64_t)i * PC; if (k > PC) k = PC; if (r->guarded && i % 32 == 0) { v_settle(&r->guard); v_check_stop(r); }
        VkDeviceMemory m; void *p = NULL; VKC(vkAllocateMemory(r->dv, V_INFO(MemoryAllocateInfo, MEMORY_ALLOCATE_INFO, .allocationSize = k, .memoryTypeIndex = (uint32_t)ty), NULL, &m)); if (r->err[0]) break;
        v_own(r, VO_MEMORY, (uint64_t)m); VkMemoryMapPlacedInfoEXT pi = { VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT, NULL, z.p + (size_t)i * PC };
        VKC(vkMapMemory2KHR(r->dv, V_INFO(MemoryMapInfoKHR, MEMORY_MAP_INFO_KHR, .pNext = &pi, .flags = VK_MEMORY_MAP_PLACED_BIT_EXT, .memory = m, .size = VK_WHOLE_SIZE), &p)); sb[i] = (VkSparseMemoryBind){ (uint64_t)i * PC, k, m, 0, 0 };
    }
    VkSparseBufferMemoryBindInfo bb = { z.b, np, sb }; VKC(vkQueueBindSparse(r->qu, 1, V_INFO(BindSparseInfo, BIND_SPARSE_INFO, .bufferBindCount = 1, .pBufferBinds = &bb), VK_NULL_HANDLE)); VKC(vkQueueWaitIdle(r->qu));
    free(sb); return r->err[0] ? bad : z;
}
static inline void v_bind(LinferVulkan *r, VkDescriptorSet s, int binding, int k, VBuf b) {
    if (r->err[0]) return;
    VkDescriptorBufferInfo bi = { b.b, 0, VK_WHOLE_SIZE };
    r->vkUpdateDescriptorSets(r->dv, 1, V_INFO(WriteDescriptorSet, WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = (uint32_t)binding, .dstArrayElement = (uint32_t)k, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi), 0, NULL);
}

// --- container ----------------------------------------------------------------------------------------
static inline uint32_t v_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t v_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline uint64_t v_tiles(const VTensor *t) { return ((uint64_t)t->rows + 63) / 64 * (((uint64_t)t->cols + 63) / 64); }
static inline int v_table(LinferVulkan *r, uint64_t size) { // tensor records of mfd; every span must lie inside its bank and the file, whole pages included
    enum { HEAD = 1 << 20 }; uint8_t *h = NULL; uint64_t end = size & ~4095ull; if (posix_memalign((void **)&h, 4096, HEAD)) return v_fail(r, "out of memory");
    ssize_t got = pread(r->mfd, h, HEAD, 0); uint32_t nb, nt; if (got < 64) { free(h); return v_fail(r, "model: short read"); }
    nb = v_u32(h + 16); nt = v_u32(h + 20); if (nb > 4096 || nt > 4096 || 64 + 32ull * nb + 128ull * nt > (uint64_t)got) { free(h); return v_fail(r, "model: bad header"); }
    r->t = calloc(nt + 1, sizeof *r->t); if (!r->t) v_fail(r, "out of memory");
    for (uint32_t i = 0; i < nt && !r->err[0]; ++i) {
        const uint8_t *p = h + 64 + 32 * nb + 128 * i; VTensor *t = r->t + i; uint64_t off = v_u64(p + 88), len = v_u64(p + 96), bo = 0; uint32_t bank = v_u32(p + 84), k = 0; uint16_t f;
        memcpy(t->name, p, 64); memcpy(&f, p + 68, 2); t->fmt = f; t->had = (int)v_u32(p + 72); t->rows = (int32_t)v_u32(p + 76); t->cols = (int32_t)v_u32(p + 80); t->w = VNONE;
        for (; k < nb; ++k) if (v_u32(h + 64 + 32 * k) == bank) { bo = v_u64(h + 64 + 32 * k + 16); break; }
        if (k == nb || bo > end || off > end - bo || len > end - bo - off || t->rows <= 0 || t->cols <= 0) { v_fail(r, "tensor %s: bad span", t->name); break; }
        t->off = bo + off; static const int width[4] = { 2, 3, 4, 8 }; const int bits = t->fmt < 4 ? width[t->fmt] : 0; t->bytes = bits ? v_tiles(t) * (512 * bits + 128) : len;
        if ((t->off & 15) || t->bytes > len || (!bits && t->fmt != 6)) { v_fail(r, "tensor %s: short, unaligned or of unknown format", t->name); break; }
        r->nt = (int)i + 1;
    }
    free(h); return r->err[0] ? EIO : 0;
}
static inline VTensor *v_find(LinferVulkan *r, const char *a, const char *b) {
    char n[80]; snprintf(n, sizeof n, "%s%s", a, b); for (int i = 0; i < r->nt; ++i) if (!strcmp(r->t[i].name, n)) return r->t + i;
    return NULL;
}
static inline uint32_t v_vec(LinferVulkan *r, const char *a, const char *b, int n) { // float index
    VTensor *t = v_find(r, a, b); if (r->err[0]) return 0;
    if (!t || t->fmt != 6 || t->bytes < 4ull * n || t->w == VNONE) { v_fail(r, "tensor %s%s: need %d float32", a, b, n); return 0; }
    return t->w * 4;
}
static inline int v_width(LinferVulkan *r, const char *a, const char *b, int fmt, int bits, int usual) { const VTensor *t = v_find(r, a, b); return t && t->fmt == fmt ? bits : usual; }
static inline VMat v_mat(LinferVulkan *r, const char *a, const char *b, int bits, int rows, int cols) {
    VTensor *t = v_find(r, a, b); VMat z = { 0, rows, cols / 64, bits, 0 }; if (r->err[0]) return z;
    if (!t || t->fmt != (bits == 4 ? 2 : 3) || t->had != (bits == 4 ? 64 : 0) || t->rows != rows || t->cols != cols || t->w == VNONE) { v_fail(r, "tensor %s%s: need %dx%d at %d bits, %srotated", a, b, rows, cols, bits, bits == 4 ? "" : "un"); return z; }
    z.w = t->w; z.split = t->split; return z;
}
static inline uint64_t v_expert(LinferVulkan *r, const char *b, const char *part, int bits, int rows, int cols) { // file offset of 256 experts
    VTensor *t = v_find(r, b, part); if (r->err[0]) return 0;
    if (!t || t->fmt != bits - 2 || t->had != 64 || t->rows != VNE * rows || t->cols != cols || (t->off & 4095)) { v_fail(r, "tensor %s%s: need %dx%d at %d bits, rotated, on a page boundary", b, part, VNE * rows, cols, bits); return 0; }
    return t->off;
}
static inline VHyper v_hyper(LinferVulkan *r, const char *p, const char *s, int inj) {
    char b[64]; snprintf(b, sizeof b, "%s%s", p, s); VHyper h = { v_vec(r, b, ".norm", VHW), v_mat(r, b, ".down", 8, 256, VHW), v_mat(r, b, ".up", v_width(r, b, ".up", 2, 4, 8), VHW, 256), { 0, 0, 0, 0, 0 }, inj };
    if (inj) h.inj = v_mat(r, b, ".inj", 8, VHC, VHW);
    return h;
}
// Assign places: vectors in piece 0, then matrices, each inside one piece, then the output matrix, which starts a piece and is cut between tile rows.
static inline int v_halves(const LinferVulkan *r, const VTensor *t) { // 8-bit matrices kept as split tiles: the output matrix and, for guesses, one step of the router path
    if (t->fmt != 3 || t->had || (t->rows & 63) || t->cols < 64 || (t->cols & 63)) return 0;
    if (!strcmp(t->name, "lm_head")) return t->rows == VVOCAB && t->cols == VH;
    if (!r->guess || strncmp(t->name, "b.", 2) || t->rows != 256 || t->cols != VHW) return 0;
    const char *p = t->name + 2; int l = 0; if (*p < '1' || *p > '9') return 0;
    while (*p >= '0' && *p <= '9' && l < VLAYERS) l = 10 * l + (*p++ - '0');
    return l >= 1 && l < VLAYERS && !strcmp(p, ".mhc.down");
}
static inline int v_place(LinferVulkan *r) {
    for (int pass = 0; pass < 3 && !r->err[0]; ++pass) for (int i = 0; i < r->nt && !r->err[0]; ++i) {
        VTensor *t = r->t + i; if (t->fmt < 2 || !strcmp(t->name, "tok_embd") || pass != (t->fmt == 6 ? 0 : t->bytes > VPIECE ? 2 : 1)) continue;
        t->split = v_halves(r, t); uint64_t n = ((t->split ? v_tiles(t) * VST : t->bytes) + 255) & ~255ull; int c = 0;
        if (pass == 2) { if (t->fmt != 3 || t->cols != VH) return v_fail(r, "tensor %s: too large", t->name); while (c < VPIECES && r->wused[c]) ++c;
            if (t->split) { // whole tile rows in each piece
                const uint32_t tr = VH / 64 * VST, per = VPIECE / tr; t->w = (uint32_t)((uint64_t)c * VPIECE / 16);
                for (uint32_t left = ((uint32_t)t->rows + 63) / 64; left; ++c) { if (c >= VPIECES) return v_fail(r, "tensor %s: no room", t->name); const uint32_t m = left < per ? left : per; r->wused[c] = (uint64_t)m * tr; left -= m; }
                continue; } } else while (c < VPIECES && r->wused[c] + n > VPIECE) ++c;
        if (c >= VPIECES || (!pass && c) || (uint64_t)c * VPIECE + n > (uint64_t)VPIECES * VPIECE) return v_fail(r, "tensor %s: no room", t->name);
        t->w = (uint32_t)(((uint64_t)c * VPIECE + r->wused[c]) / 16); for (; n; ++c) { uint64_t m = n < VPIECE - r->wused[c] ? n : VPIECE - r->wused[c]; r->wused[c] += m; n -= m; }
    }
    return r->err[0] ? EIO : 0;
}
static inline uint32_t v_take(uint64_t *used, uint64_t n) { uint64_t at = *used; *used += (n + 63) & ~63ull; return (uint32_t)at; }
static inline int v_layers(LinferVulkan *r) { // every shape the kernels rely on is checked here
    r->xb_max = 2; r->xb_mix = 0;
    for (int l = 0; l <= VLAYERS && !r->err[0]; ++l) {
        VLayer *y = r->l + l; char b[32]; uint64_t n = 0; if (l < VLAYERS) snprintf(b, sizeof b, "b.%d", l); else strcpy(b, "mtp.l");
        y->a = v_hyper(r, b, ".ahc", 1); y->m = v_hyper(r, b, ".mhc", 1); y->gate = v_mat(r, b, ".moe.gate", 8, VNE, VH); y->shw = v_mat(r, b, ".moe.sh_w", 8, 1, VH);
        y->shg = v_mat(r, b, ".moe.sh_g", 4, VEI, VH); y->shu = v_mat(r, b, ".moe.sh_u", 4, VEI, VH); y->shd = v_mat(r, b, ".moe.sh_d", 4, VH, VEI); y->xb = v_width(r, b, ".moe.exp_gu", 0, 2, 3); y->gu = v_expert(r, b, ".moe.exp_gu", y->xb, 2 * VEI, VH); y->ex = v_expert(r, b, ".moe.exp_dn", y->xb, VH, VEI);
        if (!r->err[0] && l < VLAYERS) { if (y->xb > r->xb_max) r->xb_max = y->xb; if (l && y->xb != r->l[0].xb) r->xb_mix = 1; }
        if ((y->sa = l == VLAYERS || v_find(r, b, ".sa.q"))) {
            y->q = v_mat(r, b, ".sa.q", 4, VHW, VH); y->k = v_mat(r, b, ".sa.k", 4, 512, VH); y->v = v_mat(r, b, ".sa.v", 4, 512, VH); y->o = v_mat(r, b, ".sa.o", 4, VH, 4096); y->qn = v_vec(r, b, ".sa.qn", 256); y->kn = v_vec(r, b, ".sa.kn", 256);
            y->K = v_take(&n, VMAXPOS * 512); y->V = v_take(&n, VMAXPOS * 512);
        } else {
            y->qkv = v_mat(r, b, ".dn.qkv", 4, VHW, VH); y->z = v_mat(r, b, ".dn.z", 4, 4096, VH); y->da = v_mat(r, b, ".dn.a", 8, 32, VH); y->db = v_mat(r, b, ".dn.b", 8, 32, VH); y->out = v_mat(r, b, ".dn.out", 4, VH, 4096);
            y->cw = v_vec(r, b, ".dn.conv", 4 * VHW); y->alog = v_vec(r, b, ".dn.alog", 32); y->dtb = v_vec(r, b, ".dn.dtb", 32); y->dn = v_vec(r, b, ".dn.norm", 128);
            y->cv = v_take(&n, VRING * VHW); y->rec = v_take(&n, 32 * 128 * 128); y->pend = v_take(&n, (VPEND + VSTEP) * 32 * VPU);
        }
        y->st.n = n * 4;
    }
    VTensor *e = v_find(r, "tok_embd", ""); if (!r->err[0] && (!e || e->fmt != 2 || (e->had && e->had != 64) || e->rows != VVOCAB || e->cols != VH)) v_fail(r, "tensor tok_embd: need %dx%d at 4 bits, rotated by 64 or not at all", VVOCAB, VH); else if (e) { r->emb = e->off; r->emb_had = e->had; }
    r->head = v_mat(r, "lm_head", "", 8, VVOCAB, VH); r->fin = v_hyper(r, "hc_mix", "", 0); r->mix = v_hyper(r, "mtp.mix", "", 0); r->fce = v_mat(r, "mtp.fc_emb", "", 4, VH, VH); r->fch = v_mat(r, "mtp.fc_hid", "", 4, VH, VH); r->nemb = v_vec(r, "mtp.n_emb", "", VH); r->nhid = v_vec(r, "mtp.n_hid", "", VHW);
    r->pk = v_mat(r, "b.1.ple.k_proj", "", 4, VHW, VH); r->pv = v_mat(r, "b.1.ple.v_proj", "", 4, VH, VH); r->pnk = v_vec(r, "b.1.ple.n_key", "", VHW); r->pnq = v_vec(r, "b.1.ple.n_qry", "", VHW); r->pnc = v_vec(r, "b.1.ple.n_cnv", "", VHW); r->pcw = v_vec(r, "b.1.ple.conv", "", 4 * VHW);
    const uint64_t m = VCHUNK; uint64_t *s = &r->sused, *h = &r->hused; v_take(s, 64); v_take(h, 64); // host words 0-2: position, pending updates, flush
#define N(x, n) r->x = v_take(s, m * (n))
    N(hy, VHW); N(nr, VHW); N(up, VHW); N(bufA, VHW); N(gv, VHW); N(kp, VHW); N(qnm, VHW); N(knm, VHW); N(mhy, VHW); N(dn, 256); N(inj, VHC); N(bufZ, 4096); N(att, 4096); N(b32a, 512); N(b32b, 512); N(br, VH); N(vp, VH); N(emb1, VH); N(embp, VH);
    N(exg, VTK * 1024); N(exo, VTK * VH); N(shg, VEI); N(shu, VEI); N(sho, VH); N(shw, 1); r->plecv = v_take(s, VRING * VHW); r->lg = v_take(s, (uint64_t)VSTEP * VVOCAB);
#undef N
#define N(x, n) r->x = v_take(s, m * (n) * 36) // activation records: 64 codes in two orders, scale and sum
    N(qn4, 128); N(qs, 4); N(qpl, 32); N(qr, 32); N(qe, VTK * 8); N(qsh, 8); N(qo, 64); N(qh, 128);
#undef N
    r->hnrm = v_take(s, VSTEP * 32); r->hbest = v_take(s, 2 * VSTEP * VVOCAB / 64); r->hwin = v_take(s, 2 * VSTEP * VVOCAB / 64); r->hthr = v_take(s, 2 * VSTEP); r->hlist = v_take(s, VVOCAB); r->hargs = v_take(s, 4 * VPIECES);
    for (int d = 0; d < 2 && r->guess; ++d) { r->g[d].nr = v_take(s, VSTEP * VHW); r->g[d].up = v_take(s, VSTEP * VHW); r->g[d].dn = v_take(s, VSTEP * 256); r->g[d].qn = v_take(s, VSTEP * 128 * 36); r->g[d].qs = v_take(s, VSTEP * 4 * 36); r->g[d].qp = v_take(s, VSTEP * 32 * 36); }
    r->h_emb = v_take(h, m * VH); r->h_memb = v_take(h, m * VH); r->h_ple = v_take(h, m * VH); r->h_rl = v_take(h, m * VNE); r->h_sel = v_take(h, m * VTK * 2); r->h_wt = v_take(h, m * VTK); r->h_out = v_take(h, m * 2); r->h_trig = v_take(h, VMAXPOS * 64); r->h_gl = v_take(h, 2 * VSTEP * VNE);
    return r->err[0] ? EIO : 0;
}
static inline uint64_t v_mix64(uint64_t v) { v += 0x9E3779B97F4A7C15ull; v = (v ^ v >> 30) * 0xBF58476D1CE4E5B9ull; v = (v ^ v >> 27) * 0x94D049BB133111EBull; return v ^ v >> 31; }
static inline uint64_t v_hash_tables(LinferVulkan *r) { // Engram: odd multipliers and the first 16 primes above 9,999,999; returns the number of rows
    uint64_t half = 0x7FFFFFFFFFFFFFFFull / VVOCAB / 2, p = 9999999, tot = 0; for (int i = 0; i < 3; ++i) r->mult[i] = 2 * (v_mix64(1234 + 0x9E3779B97F4A7C15ull * (i + 1)) % half) + 1;
    for (int h = 0; h < 16; ++h) { for (;;) { ++p; int ok = p % 2; for (uint64_t d = 3; ok && d * d <= p; d += 2) ok = p % d != 0; if (ok) break; } r->vs[h] = p; r->vo[h] = tot; tot += p; }
    return tot;
}
static inline void v_unplane(const uint8_t *tile, uint8_t *out) { // HQ8 bit planes to bytes: word k + 8h holds weights 32h + 8b + k
    for (int r = 0; r < 64; ++r) { const uint8_t *s = tile + 64 * r; uint8_t *o = out + 64 * r;
        for (int by = 0; by < 8; ++by) { uint64_t x = 0, t; for (int p = 0; p < 8; ++p) x |= (uint64_t)s[8 * p + by] << (8 * p);
            t = (x ^ x >> 7) & 0x00AA00AA00AA00AAull; x ^= t ^ t << 7; t = (x ^ x >> 14) & 0x0000CCCC0000CCCCull; x ^= t ^ t << 14; t = (x ^ x >> 28) & 0x00000000F0F0F0F0ull; x ^= t ^ t << 28;
            for (int k = 0; k < 8; ++k) o[4 * (k + 8 * (by >> 2)) + (by & 3)] = (uint8_t)(x >> (8 * k)); } }
    memcpy(out + 4096, tile + 4096, 128);
}
static inline uint32_t v_gu(int bits) { return 512u * (512 * (uint32_t)bits + 128); } // bytes of one expert's gate and up; down is half of it
static inline uint32_t v_xsize(int bits) { return v_gu(bits) / 2 * 3; }
// Slots for a cache of `mib` MiB. When routed expert widths vary across layers or differ in the drafter, VDRAFTX slots are reserved for the drafter in the last buffer.
static inline void v_slots(const LinferVulkan *r, int mib, int *slots, int *extra) {
    const uint32_t a = v_xsize(r->xb_max), b = v_xsize(r->l[VLAYERS].xb); *extra = (r->xb_mix || a != b) ? VDRAFTX : 0;
    const uint64_t n = (((uint64_t)mib << 20) - (uint64_t)*extra * b) / a, top = (uint64_t)(VBANKS - !!*extra) * (VBANK / a); *slots = (int)(n < top ? n : top);
}
static inline uint8_t *v_slot(const LinferVulkan *r, int s, uint32_t *sel) { // address of a slot; sel: buffer and offset in 8-byte units
    const int own = s >= r->io.nslot; const uint32_t n = v_xsize(own ? r->l[VLAYERS].xb : r->xb_max), per = VBANK / n, i = (uint32_t)(own ? s - r->io.nslot : s);
    sel[0] = own ? VBANKS - 1 : i / per; const uint64_t at = (uint64_t)(own ? i : i % per) * n; sel[1] = (uint32_t)(at / 8); return r->E[sel[0]].p + at;
}
// Split tile of an 8-bit matrix: high nibbles (2048 bytes), scales (128), per row the norm of the dropped nibbles in units of 60/255,
// rounded up in integers (64), low nibbles (2048). A scan reads the first half only; the nibbles are in the order of a 4-bit tile.
static inline void v_split(const uint8_t *o, uint8_t *out) { // o: from v_unplane; stage in cached stack RAM before WC copy
    uint8_t d[VST]; memset(d, 0, VST); memcpy(d + 2048, o + 4096, 128);
    for (int r = 0; r < 64; ++r) { int e = 0; for (int p = 0; p < 64; ++p) { const int v = o[r * 64 + p], i = 32 * (p >> 5) + 8 * (p & 3) + (p >> 2 & 7), s = 4 * (i & 1), y = 2 * (v & 15) - 15; d[r * 32 + i / 2] |= (uint8_t)((v >> 4) << s); d[2240 + r * 32 + i / 2] |= (uint8_t)((v & 15) << s); e += y * y; }
        int lo = 0, hi = 255; while (lo < hi) { int m = (lo + hi) >> 1; if (m * m * 14400 < e * 65025) lo = m + 1; else hi = m; } d[2176 + r] = (uint8_t)lo; } // (60u / 255)^2 >= e / 4; e <= 64 * 225 needs exactly 255
    memcpy(out, d, VST);
}
static inline uint8_t *v_tile(const LinferVulkan *r, const VTensor *t, uint64_t i) { // address of split tile i; pieces hold whole tile rows
    const uint64_t G = (uint64_t)t->cols / 64, tr = G * VST, at = (uint64_t)t->w * 16; uint64_t row = i / G, c = at / VPIECE, o = at % VPIECE; const uint64_t per = (VPIECE - o) / tr;
    if (row >= per) { row -= per; o = 0; c += 1 + row / (VPIECE / tr); row %= VPIECE / tr; } return r->W[c].p + o + row * tr + i % G * VST;
}
static inline void *v_loader(void *p) { // several threads share next_tensor and split-tile slices (next_split)
    enum { CAP = 4224 * 1984, SCAP = 4224 * 512 }; LinferVulkan *r = p; uint8_t *b, o[4224]; int bad = posix_memalign((void **)&b, 4096, CAP + 8192); if (bad) b = NULL;
    while (!bad && !__atomic_load_n(&r->load_failed, __ATOMIC_RELAXED) && !__atomic_load_n(&r->stop, __ATOMIC_ACQUIRE)) {
        int i = __atomic_fetch_add(&r->next_tensor, 1, __ATOMIC_RELAXED); if (i >= r->nt) break; const VTensor *t = r->t + i; if (t->w == VNONE || t->split) continue;
        for (uint64_t x = 0, n; x < t->bytes && !bad; x += n) {
            uint64_t at = (uint64_t)t->w * 16 + x, left = VPIECE - at % VPIECE, a = (t->off + x) & ~4095ull, skip = t->off + x - a, g = 0; n = t->bytes - x; if (n > CAP) n = CAP; if (n > left) n = left;
            const uint64_t len = (skip + n + 4095) & ~4095ull; while (g < len && !bad) { ssize_t k = pread(r->mfd, b + g, len - g, (off_t)(a + g)); if (k <= 0) bad = 1; else g += (uint64_t)k; }
            if (bad) break;
            uint8_t *d = r->W[at / VPIECE].p + at % VPIECE;
            if (t->fmt != 3) memcpy(d, b + skip, n); else for (uint64_t y = 0; y < n; y += 4224) { v_unplane(b + skip + y, o); memcpy(d + y, o, 4224); }
        }
    }
    while (!bad && !__atomic_load_n(&r->load_failed, __ATOMIC_RELAXED) && !__atomic_load_n(&r->stop, __ATOMIC_ACQUIRE)) {
        int s = __atomic_fetch_add(&r->next_split, 1, __ATOMIC_RELAXED), rem = s, i = 0;
        for (; i < r->nt; ++i) if (r->t[i].w != VNONE && r->t[i].split) { int ns = (int)((r->t[i].bytes + SCAP - 1) / SCAP); if (rem < ns) break; rem -= ns; }
        if (i >= r->nt) break;
        const VTensor *t = r->t + i; uint64_t x = (uint64_t)rem * SCAP, n = t->bytes - x; if (n > SCAP) n = SCAP;
        uint64_t a = (t->off + x) & ~4095ull, skip = t->off + x - a, len = (skip + n + 4095) & ~4095ull, g = 0;
        while (g < len && !bad) { ssize_t k = pread(r->mfd, b + g, len - g, (off_t)(a + g)); if (k <= 0) bad = 1; else g += (uint64_t)k; }
        if (!bad) for (uint64_t y = 0; y < n; y += 4224) { v_unplane(b + skip + y, o); v_split(o, v_tile(r, t, (x + y) / 4224)); }
    }
    if (bad) __atomic_store_n(&r->load_failed, 1, __ATOMIC_RELAXED);
    free(b); return NULL;
}
static inline int v_buffers(LinferVulkan *r) { // allocate, bind; the experts' slots come last
    r->S = v_buffer(r, r->sused * 4, 0); r->Hb = v_buffer(r, r->hused * 4, 1); for (int l = 0; l <= VLAYERS && !r->err[0]; ++l) { VLayer *y = r->l + l; y->st = v_buffer(r, y->st.n, 0); v_bind(r, y->set, 0, 0, y->st); v_bind(r, y->set, 1, 0, y->st); if (y->st.p) memset(y->st.p, 0, y->st.n); }
    for (int c = 0; c < VPIECES && !r->err[0]; ++c) if (r->wused[c]) r->W[c] = v_buffer(r, r->wused[c], 0);
    const uint32_t xn = v_xsize(r->xb_max); const int per = VBANK / xn;
    for (int c = 0; c < VBANKS && !r->err[0]; ++c) { const int k = r->io.nslot - c * per; r->E[c] = k > 0 ? v_buffer(r, (uint64_t)(k > per ? per : k) * xn, 0) : c == VBANKS - 1 && r->io.extra ? v_buffer(r, (uint64_t)r->io.extra * v_xsize(r->l[VLAYERS].xb), 0) : r->E[0]; }
    if (r->err[0]) return EIO;
    memset(r->S.p, 0, r->S.n); memset(r->Hb.p, 0, r->Hb.n); r->hf = (float *)(void *)r->Hb.p; r->hi = (uint32_t *)(void *)r->Hb.p;
    for (int i = 0; i < VPIECES; ++i) { v_bind(r, r->ws[i], 0, 0, r->W[r->wused[i] ? i : 0]); for (int c = 0; c < VBANKS; ++c) v_bind(r, r->ws[i], 1, c, r->E[c]); v_bind(r, r->ws[i], 2, 0, r->S); v_bind(r, r->ws[i], 3, 0, r->Hb); v_bind(r, r->ws[i], 4, 0, r->S); }
    return r->err[0] ? EIO : 0;
}

// --- recording ----------------------------------------------------------------------------------------
static inline void v_weights(LinferVulkan *r, int c) { if (c != r->curw && !r->err[0]) r->vkCmdBindDescriptorSets(r->cb, VK_PIPELINE_BIND_POINT_COMPUTE, r->pl, 0, 1, &r->ws[c], 0, NULL); r->curw = c; }
static inline void v_state(LinferVulkan *r, const VLayer *y) { if (y != r->curl && !r->err[0]) r->vkCmdBindDescriptorSets(r->cb, VK_PIPELINE_BIND_POINT_COMPUTE, r->pl, 1, 1, &y->set, 0, NULL); r->curl = y; }
static inline void v_dispatch(LinferVulkan *r, int k, int gx, int gy, int n, const uint32_t *a) {
    if (r->err[0]) return;
    ++r->dispatches; r->vkCmdBindPipeline(r->cb, VK_PIPELINE_BIND_POINT_COMPUTE, r->k[k]); r->vkCmdPushConstants(r->cb, r->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 * n, a); if (r->indirect) r->vkCmdDispatchIndirect(r->cb, r->S.b, r->indirect); else r->vkCmdDispatch(r->cb, (uint32_t)gx, (uint32_t)gy, 1);
}
#define GO(k, gx, gy, ...) do { const uint32_t a_[] = { __VA_ARGS__ }; v_weights(r, 0); v_dispatch(r, VP_##k, gx, gy, sizeof a_ / 4, a_); } while (0)
#define BAR() v_barrier(r, 0)
static inline void v_barrier(LinferVulkan *r, int host) {
    VkMemoryBarrier m = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | (host ? VK_ACCESS_HOST_READ_BIT : 0) };
    if (!r->err[0]) r->vkCmdPipelineBarrier(r->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (host ? VK_PIPELINE_STAGE_HOST_BIT : 0), 0, 1, &m, 0, NULL, 0, NULL);
}
enum { V_TO_S, V_TO_HOST, V_TO_LAYER }; // V_TO_LAYER writes a ring indexed by position
// y = m x for M tokens. q: activation records (float index in S), qs: records per token, seg: how many workgroup rows share a sum
static inline void v_gemm(LinferVulkan *r, VMat m, int seg, uint32_t q, uint32_t qs, uint32_t y, uint32_t ys, int M, int dst) {
    static const float off[3] = { -8.f, -128.f, -120.5f / 16 }; const int nt = M <= 4 ? M : 8, v = nt == 8 ? 4 : nt - 1, big = m.bits == 8, unit = VPIECE / 16; uint32_t o; memcpy(&o, &off[m.split == 2 ? 2 : big], 4); const int k = m.split ? VP_SPLIT + 10 * (m.split - 1) + 5 * (seg == 8) : VP_GEMM + 15 * big + 5 * (seg == 1 ? 0 : seg == 4 ? 1 : 2);
    uint32_t a[] = { m.w % unit, 0, (uint32_t)m.groups, q / 4, qs, y, ys, dst == V_TO_LAYER, (uint32_t)M, o, 0, (uint32_t)dst }; const uint32_t tile = (uint32_t)m.groups * (m.split ? VST / 16 : big ? 264 : 136); int c = (int)(m.w / unit);
    for (uint32_t left = (uint32_t)m.rows; left && !r->err[0]; ++c, a[0] = 0) {
        uint32_t n = (unit - a[0]) / tile * 64; if (n > left) n = left; if (!n || c >= VPIECES) { v_fail(r, "matrix crosses a piece"); return; }
        a[1] = n; v_weights(r, c); v_dispatch(r, k + v, (int)(n + 63) / 64, (M + nt - 1) / nt, 12, a); a[5] += n; left -= n;
    }
}
#define GEMM(m, seg, q, qs, y, ys) v_gemm(r, m, seg, q, qs, y, ys, M, V_TO_S)
static inline void v_hyper_step(LinferVulkan *r, const VHyper *w, int M, uint32_t y, uint32_t inj, uint32_t plain, uint32_t rot) {
    GO(HNORM, M * VHC, 1, y, w->norm, VHC, r->nr, r->qn4 / 4, 0, 0); BAR();
    GEMM(w->down, 8, r->qn4, 128, r->dn, 256); if (w->has) GEMM(w->inj, 8, r->qn4, 128, inj, VHC);
    BAR(); GO(SILUQ, M, 1, r->dn, r->qs / 4, w->up.bits == 4); BAR(); GEMM(w->up, 1, r->qs, 4, r->up, VHW); BAR();
    GO(HMIX, M, 1, r->nr, r->up, plain / 4, rot == VNONE ? VNONE : rot / 4); BAR();
}
static inline void v_keys(LinferVulkan *r, const VLayer *y, int M) { v_state(r, y); GO(KV, M, 2, r->b32a, r->b32b, y->kn, y->K, y->V, r->h_trig); BAR(); }
static inline void v_attend(LinferVulkan *r, const VLayer *y, int M, uint32_t qr, int off, int keys) { // off: token index of the only query, whose keys are cached already
    GEMM(y->q, 1, qr, 32, r->bufA, VHW); if (keys) { GEMM(y->k, 1, qr, 32, r->b32a, 512); GEMM(y->v, 1, qr, 32, r->b32b, 512); }
    BAR(); if (keys) v_keys(r, y, M);
    v_state(r, y); GO(ATTN, 16, M, r->bufA, y->qn, y->K, y->V, r->att, r->h_trig, (uint32_t)off); BAR(); GO(QUANT, 8, M, r->att, 4096, 64, VNONE, r->qo / 4, 0); BAR(); GEMM(y->o, 1, r->qo, 64, r->br, VH); BAR();
}
static inline void v_gate(LinferVulkan *r, const VLayer *y, int M) { // router logits for the CPU, then the shared expert while the CPU works
    v_gemm(r, y->gate, 4, r->qpl, 32, r->h_rl, VNE, M, V_TO_HOST); GEMM(y->shw, 4, r->qpl, 32, r->shw, 1); v_barrier(r, 1); if (!r->err[0]) r->vkCmdSetEvent(r->cb, r->ev, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    GEMM(y->shg, 4, r->qr, 32, r->shg, VEI); GEMM(y->shu, 4, r->qr, 32, r->shu, VEI); BAR(); GO(SWIGLU, M, 1, r->shg, r->shu, VEI, r->qsh / 4); BAR(); GEMM(y->shd, 1, r->qsh, 8, r->sho, VH); BAR();
}
static inline void v_experts(LinferVulkan *r, int bits, int M, uint32_t y) {
    const uint32_t gu[] = { 2 * VEI, 32, r->qr / 4, 0, r->exg, r->h_sel, 0 }, dn[] = { VH, 8, r->qe / 4, 1, r->exo, r->h_sel, v_gu(bits) / 8 }; const int k = bits == 2 ? VP_EXPERT2 : VP_EXPERT3;
    v_weights(r, 0); v_dispatch(r, k, 2 * VEI / 64, M * VTK, 7, gu); BAR(); GO(SWIGLU, M * VTK, 1, r->exg, r->exg + VEI, 2 * VEI, r->qe / 4); BAR();
    v_dispatch(r, k, VH / 64, M * VTK, 7, dn); BAR(); GO(MOEOUT, M * VH / 64, 1, y, r->inj, r->sho, r->shw, r->exo, r->h_wt, (uint32_t)M); BAR();
}
// Guess the routes of layers l and l + 1: the state after layer l - 1 goes through their router paths, with the high nibbles of `down`. Only prefetch reads the result.
static inline void v_look(LinferVulkan *r, int l, int M) {
    const int n = l + 1 < VLAYERS ? 2 : 1;
#define EACH for (int d = 0; d < n; ++d)
    EACH GO(HNORM, M * VHC, 1, r->hy, r->l[l + d].m.norm, VHC, r->g[d].nr, r->g[d].qn / 4, 0, 0);
    BAR(); EACH { VMat a = r->l[l + d].m.down; a.split = 2; GEMM(a, 8, r->g[d].qn, 128, r->g[d].dn, 256); }
    BAR(); EACH GO(SILUQ, M, 1, r->g[d].dn, r->g[d].qs / 4, r->l[l + d].m.up.bits == 4);
    BAR(); EACH GEMM(r->l[l + d].m.up, 1, r->g[d].qs, 4, r->g[d].up, VHW);
    BAR(); EACH GO(HMIX, M, 1, r->g[d].nr, r->g[d].up, r->g[d].qp / 4, VNONE);
    BAR(); EACH v_gemm(r, r->l[l + d].gate, 4, r->g[d].qp, 32, r->h_gl + (uint32_t)(d * VSTEP * VNE), VNE, M, V_TO_HOST);
#undef EACH
    v_barrier(r, 1); if (!r->err[0]) r->vkCmdSetEvent(r->cb, r->pe, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
}
static inline void v_layer(LinferVulkan *r, int l, int M) { // up to the router logits
    const VLayer *y = r->l + l;
    if (l == 1) { // Engram memory
        GO(QUANT, 4, M, r->h_ple, VH, 32, VNONE, r->qr / 4, 1); BAR(); GEMM(r->pk, 1, r->qr, 32, r->kp, VHW); GEMM(r->pv, 1, r->qr, 32, r->vp, VH); GO(HNORM, M * VHC, 1, r->hy, r->pnq, VHC, r->qnm, VNONE, 0, 0); BAR();
        GO(HNORM, M * VHC, 1, r->kp, r->pnk, VHC, r->knm, VNONE, 0, 0); BAR(); GO(PLEGATE, M * VHC, 1, r->knm, r->qnm, r->vp, r->gv); BAR(); GO(HNORM, M * VHC, 1, r->gv, r->pnc, VHC, r->plecv, VNONE, 0, 1); BAR(); GO(PLEOUT, M * VHW / 64, 1, r->hy, r->gv, r->plecv, r->pcw, (uint32_t)M); BAR();
    }
    v_hyper_step(r, &y->a, M, r->hy, r->inj, r->qpl, r->qr);
    if (y->sa) v_attend(r, y, M, r->qr, 0, 1); else {
        v_state(r, y); v_gemm(r, y->qkv, 1, r->qr, 32, y->cv, VHW, M, V_TO_LAYER); GEMM(y->z, 1, r->qr, 32, r->bufZ, 4096); GEMM(y->da, 4, r->qpl, 32, r->b32a, 32); GEMM(y->db, 4, r->qpl, 32, r->b32b, 32); BAR();
        GO(DELTA, 32, 1, y->cv, y->cw, r->b32a, r->b32b, r->bufZ, y->alog, y->dtb, y->dn, y->rec, y->pend, M <= VSTEP, r->att, (uint32_t)M); BAR(); GO(QUANT, 8, M, r->att, 4096, 64, VNONE, r->qo / 4, 0); BAR(); GEMM(y->out, 1, r->qo, 64, r->br, VH); BAR(); }
    GO(INJECT, M * VH / 256, 1, r->hy, r->br, r->inj, (uint32_t)M); BAR(); v_hyper_step(r, &y->m, M, r->hy, r->inj, r->qpl, r->qr); v_gate(r, y, M);
}
// Greedy token of M rows of activations without the full product (K_HPREP to K_HPICK): scan the high nibbles, bound the rest, score exactly what is left.
static inline void v_pick(LinferVulkan *r, int M) {
    const uint32_t per = VPIECE / (VH / 64 * VST) * 64, c0 = r->head.w / (VPIECE / 16); const int np = (int)((VVOCAB + per - 1) / per), nt = M <= 4 ? M : 8, v = nt == 8 ? 4 : nt - 1;
    uint32_t a[] = { 0, 0, 0, r->qpl / 4, (uint32_t)M, r->lg, r->hnrm, r->hbest, r->hwin, r->hthr, r->hlist, r->hargs, VVOCAB, r->h_out, (uint32_t)np };
    v_weights(r, 0); v_dispatch(r, VP_HPREP, M, 1, 15, a); BAR();
    for (int pass = 0; pass < 4 && !r->err[0]; ++pass) {
        for (int i = 0; i < np; ++i) { // one pass over the pieces of the matrix
            a[2] = (uint32_t)i * per; a[1] = VVOCAB - a[2] < per ? VVOCAB - a[2] : per; a[11] = r->hargs + 4 * (uint32_t)i; v_weights(r, (int)c0 + i);
            if (!pass) v_dispatch(r, VP_HSCAN + v, (int)a[1] / 64, (M + nt - 1) / nt, 15, a); else if (pass == 1) v_dispatch(r, VP_HTHR, M, 1, 15, a); else if (pass == 2) v_dispatch(r, VP_HLIST, (int)(a[1] + 255) / 256, 1, 15, a);
            else { r->indirect = a[11] * 4ull; v_dispatch(r, VP_HEXACT, 0, 0, 15, a); r->indirect = 0; }
        }
        VkMemoryBarrier m = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT };
        if (!r->err[0]) r->vkCmdPipelineBarrier(r->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &m, 0, NULL, 0, NULL);
    }
    a[11] = r->hargs; v_weights(r, 0); v_dispatch(r, VP_HPICK, M, 1, 15, a); v_barrier(r, 1);
}
enum { V_PICK, V_DRAFT, V_LOGITS }; // greedy token; draft with its probability, from the high nibbles of the first `rows` rows; greedy token and all logits
static inline void v_logits(LinferVulkan *r, const VHyper *w, int M, uint32_t y, int rows, int mode) {
    v_hyper_step(r, w, M, y, r->inj, r->qpl, VNONE); if (mode == V_PICK) { v_pick(r, M); return; }
    const int prob = mode == V_DRAFT; VMat m = r->head; m.rows = rows; if (prob) m.split = 2; GEMM(m, 1, r->qpl, 32, r->lg, (uint32_t)rows); BAR(); GO(ARGMAX, M, 1, r->lg, (uint32_t)rows, r->h_out, (uint32_t)prob, 0); v_barrier(r, 1);
}
static inline void v_begin(LinferVulkan *r, VProg *p) {
    r->cb = NULL; VKC(vkAllocateCommandBuffers(r->dv, V_INFO(CommandBufferAllocateInfo, COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = r->cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1), &r->cb)); if (r->err[0]) return;
    p->c[p->n++] = r->cb; VKC(vkBeginCommandBuffer(r->cb, V_INFO(CommandBufferBeginInfo, COMMAND_BUFFER_BEGIN_INFO, .flags = 0))); r->curw = -1; r->curl = NULL; BAR();
}
static inline void v_end(LinferVulkan *r) { VKC(vkEndCommandBuffer(r->cb)); }
// Program of `key`; *fresh: record it. One that is not kept lives until v_done.
static inline VProg *v_program(LinferVulkan *r, int key, int keep, int *fresh) {
    *fresh = 0; for (int i = 0; i < r->nprog; ++i) if (r->prog[i].key == key) return &r->prog[i];
    *fresh = 1; VProg *p = keep && r->nprog < VPROGS ? &r->prog[r->nprog++] : &r->tmp; p->key = key; p->n = 0; return p;
}

// --- one step -------------------------------------------------------------------------------------------
static inline void v_submit(LinferVulkan *r, VkCommandBuffer c, int last) { // host writes made before this call are visible to the GPU
    v_check_stop(r); if (!r->err[0]) ++r->submits;
    VKC(vkQueueSubmit(r->qu, 1, V_INFO(SubmitInfo, SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c), last ? r->fence : VK_NULL_HANDLE));
}
static inline void v_done(LinferVulkan *r) {
    if (r->err[0]) return;
    VkResult e = r->vkWaitForFences(r->dv, 1, &r->fence, VK_TRUE, VTIMEOUT_MS * 1000000ull); if (e) { r->lost = 1; v_fail(r, "the GPU did not finish within 60 s or was lost (%d)", (int)e); return; }
    VKC(vkResetFences(r->dv, 1, &r->fence)); if (r->tmp.n) { r->vkFreeCommandBuffers(r->dv, r->cp, (uint32_t)r->tmp.n, r->tmp.c); r->tmp.n = 0; }
}
static inline void v_io(LinferVulkan *r) { if (r->io.err[0]) v_fail(r, "flash: %s", r->io.err); }
// The 8 largest of 256 values, largest first, the earlier index first among equals. NaN ranks last, as in cuda/resident.cu; the bounds keep every difference of two values a number.
static inline void v_top8(const float *x, int *ix, float *w) {
    float v[VTK]; int n = 0;
    for (int e = 0; e < VNE; ++e) { const float a = x[e] >= -3e38f ? fminf(x[e], 3e38f) : -3e38f; if (n == VTK && !(a > v[VTK - 1])) continue; int k = n < VTK ? n++ : VTK - 1; while (k && a > v[k - 1]) { v[k] = v[k - 1]; ix[k] = ix[k - 1]; --k; } v[k] = a; ix[k] = e; }
    float s = 0; for (int k = 0; k < VTK; ++k) s += w[k] = expf(v[k] - v[0]);
    for (int k = 0; k < VTK; ++k) w[k] /= s;
}
static inline void v_fetch(LinferVulkan *r, int key, int s, uint8_t *d) { // queue the reads of an expert
    const int l = key / VNE, e = key % VNE; const uint32_t gu = v_gu(r->l[l].xb); v_read(&r->io, r->mfd, r->l[l].gu + (uint64_t)e * gu, d, gu, s); v_read(&r->io, r->mfd, r->l[l].ex + (uint64_t)e * (gu / 2), d + gu, gu / 2, s);
}
// Experts that the guessed logits of layers l and l + 1 pick: all eight per token, then the first VNEXT. Cached ones become the most recently used, the others are wanted.
static inline void v_guesses(LinferVulkan *r, int l, int M) {
    r->nwant = r->iwant = 0;
    for (int d = 0; d < 2 && l + d < VLAYERS; ++d) { int ix[VSTEP][VTK]; float w[VTK]; for (int m = 0; m < M; ++m) v_top8(r->hf + r->h_gl + (d * VSTEP + m) * VNE, ix[m], w);
        for (int k = 0; k < (d ? VNEXT : VTK); ++k) for (int m = 0; m < M; ++m) { const int key = (l + d) * VNE + ix[m][k], s = r->io.slot_of[key]; if (s >= 0) v_front(&r->io, s); else r->want[r->nwant++] = key; } }
}
static inline void v_prefetch(LinferVulkan *r) { // at most two experts at a time, so that a real miss does not queue behind guesses
    v_reap(&r->io);
    while (r->iwant < r->nwant && r->io.loading < 2 && !r->io.err[0]) { const int key = r->want[r->iwant++]; int miss; uint32_t sel[2]; if (r->io.slot_of[key] >= 0) continue;
        const int s = v_lookup(&r->io, key, &miss); if (s < 0) { r->nwant = 0; break; }
        ++r->io.guesses; v_fetch(r, key, s, v_slot(r, s, sel)); v_enter(&r->io, 0); }
}
static inline void v_wait_router(LinferVulkan *r, int l, int M, int guess) { // the GPU signals; polling keeps the reaction under a microsecond. With `guess` the layer signals its guesses first, and they are read until the real logits arrive
    if (r->err[0]) return;
    const double t = v_ms(); VkResult e, g = guess ? VK_EVENT_RESET : VK_EVENT_SET; r->nwant = r->iwant = 0;
    for (;;) { e = r->vkGetEventStatus(r->dv, r->ev); if (g == VK_EVENT_RESET && (g = r->vkGetEventStatus(r->dv, r->pe)) == VK_EVENT_SET) v_guesses(r, l, M);
        if ((e != VK_EVENT_RESET && g != VK_EVENT_RESET) || e < 0 || g < 0 || v_ms() - t > VTIMEOUT_MS) break;
        if (guess) v_prefetch(r); }
    if (e != VK_EVENT_SET || g != VK_EVENT_SET) { r->lost = 1; v_fail(r, "the GPU did not answer within 60 s or was lost (%d)", (int)(e != VK_EVENT_SET ? e : g)); return; }
    VKC(vkResetEvent(r->dv, r->ev)); if (guess) VKC(vkResetEvent(r->dv, r->pe));
}
static inline void v_route(LinferVulkan *r, int l, int M) { // choose the experts, read the missing ones, tell the GPU where they are
    if (r->err[0]) return;
    ++r->io.epoch; int at[VCHUNK * VTK];
    for (int m = 0; m < M; ++m) { int ix[VTK]; v_top8(r->hf + r->h_rl + m * VNE, ix, r->hf + r->h_wt + m * VTK);
        for (int k = 0; k < VTK; ++k) { const int key = l * VNE + ix[k]; int miss, s = at[m * VTK + k] = v_lookup(&r->io, key, &miss); if (s < 0) { v_fail(r, "expert cache is too small"); return; }
            uint8_t *d = v_slot(r, s, r->hi + r->h_sel + 2 * (m * VTK + k)); if (miss) v_fetch(r, key, s, d); } }
    v_filled(&r->io, at, M * VTK); v_io(r);
}
static inline float v_half(uint16_t h) { // binary16 to float
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = h >> 10 & 31, m = h & 1023; float f; if (!e) { f = (float)m * 0x1p-24f; return s ? -f : f; }
    s |= (e == 31 ? 255u : e + 112) << 23 | m << 13; memcpy(&f, &s, 4); return f;
}
static inline void v_queue_embedding(LinferVulkan *r, const int32_t *tok, int M) { for (int m = 0; m < M; ++m) v_read(&r->io, r->mfd, (r->emb & ~4095ull) + (uint64_t)(tok[m] >> 6) * VEROW, r->pages + (size_t)m * VEBUF, r->emb & 4095 ? VEBUF : VEROW, -1); }
static inline void v_embedding(LinferVulkan *r, const int32_t *tok, int M, float *out) {
    for (int m = 0; m < M; ++m) for (int g = 0, row = tok[m] & 63; g < VH / 64; ++g) {
        const uint8_t *b = r->pages + (size_t)m * VEBUF + (r->emb & 4095) + g * 2176; uint16_t h; memcpy(&h, b + 2048 + 2 * row, 2); float s = v_half(h), *x = out + (size_t)m * VH + 64 * g;
        for (int c = 0; c < 64; ++c) x[c] = s * ((float)(b[row * 32 + (c >> 1)] >> (4 * (c & 1)) & 15) - 8.f);
        if (r->emb_had) { for (int l = 1; l < 64; l <<= 1) for (int i = 0; i < 64; i += 2 * l) for (int j = i; j < i + l; ++j) { float a = x[j], q = x[j + l]; x[j] = a + q; x[j + l] = a - q; } for (int c = 0; c < 64; ++c) x[c] *= .125f; }
    }
}
static inline void v_queue_engram(LinferVulkan *r, int M, int pos) { // rows of the 2-gram and 3-gram ending at each token; an end-of-document token cuts the history
    for (int m = 0; m < M; ++m) { const int p = pos + m, a = p > 0 ? r->hist[p - 1] : VPAD, b = p > 1 ? r->hist[p - 2] : VPAD; const uint64_t s2 = a == VPAD || b == VPAD ? VPAD : b; uint64_t x = (uint64_t)r->hist[p] * r->mult[0] ^ (uint64_t)a * r->mult[1];
        for (int h = 0; h < 16; ++h) { if (h == 8) x ^= s2 * r->mult[2]; r->erow[m][h] = x % r->vs[h] + r->vo[h]; v_read(&r->io, r->efd, r->erow[m][h] / 60 * 4096, r->pages + (size_t)VCHUNK * VEBUF + (size_t)(m * 16 + h) * 4096, 4096, -1); } }
}
static inline void v_engram(LinferVulkan *r, int M, float *out) {
    for (int m = 0; m < M; ++m) for (int h = 0; h < 16; ++h) { const uint8_t *b = r->pages + (size_t)VCHUNK * VEBUF + (size_t)(m * 16 + h) * 4096; int s = (int)(r->erow[m][h] % 60); uint16_t f[2]; memcpy(f, b + 3840 + 4 * s, 4);
        float *o = out + m * VH + h * 128, k[2] = { v_half(f[0]), v_half(f[1]) }; for (int c = 0; c < 128; ++c) o[c] = k[c >> 6] * ((float)(b[s * 64 + (c >> 1)] >> (4 * (c & 1)) & 15) - 8.f); }
}
static inline void v_set_step(LinferVulkan *r, int pos, int np, int flush) { r->hi[0] = (uint32_t)pos; r->hi[1] = (uint32_t)np; r->hi[2] = (uint32_t)flush; }
enum { V_FORWARD = 1 << 24, V_MTP = 2 << 24, V_AHEAD = 1 << 20, V_ALL = 1 << 21, V_GUESS = 1 << 22 };
static inline void v_wait_go(LinferVulkan *r, int l) {
    VkMemoryBarrier m = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
    if (!r->err[0]) r->vkCmdWaitEvents(r->cb, 1, &r->go[l], VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 1, &m, 0, NULL, 0, NULL);
}
static inline void v_run(LinferVulkan *r, const int32_t *tok, int M, int all, int logits) { // backbone over M tokens at position len; greedy token of the last or of all, and all logits if asked
    const int flush = r->npend >= VPEND, pos = r->len, n = all ? M : 1, ahead = r->ahead && all, guess = r->guess && all; int fresh; memcpy(r->hist + pos, tok, 4 * (size_t)M); r->pbase = flush || M > VSTEP ? 0 : r->npend; r->verified = M;
    v_queue_embedding(r, tok, M); v_queue_engram(r, M, pos); v_drain(&r->io); v_io(r); if (r->err[0]) return;
    v_embedding(r, tok, M, r->hf + r->h_emb); v_engram(r, M, r->hf + r->h_ple); v_set_step(r, pos, r->npend, flush);
    VProg *p = v_program(r, V_FORWARD | M | n << 8 | (ahead ? V_AHEAD : 0) | (logits ? V_ALL : 0) | (guess ? V_GUESS : 0), M == VCHUNK || M <= VSTEP, &fresh);
    for (int l = 0; fresh && l <= VLAYERS && !r->err[0]; ++l) {
        v_begin(r, p); if (l && ahead) v_wait_go(r, l - 1);
        if (!l) { GO(LOADH, M * VH / 64, 1, r->h_emb, r->hy, (uint32_t)M, VHC); BAR(); } else v_experts(r, r->l[l - 1].xb, M, r->hy);
        if (guess && l && l < VLAYERS) v_look(r, l, M);
        if (l < VLAYERS) v_layer(r, l, M); else v_logits(r, &r->fin, n, r->hy + (uint32_t)(M - n) * VHW, VVOCAB, logits ? V_LOGITS : V_PICK);
        v_end(r); }
    if (ahead) { // on any error v_release sets every event before it waits for the queue
        if (!r->err[0]) { r->held = 1; v_submit(r, p->c[0], 0); }
        for (int l = 0; l < VLAYERS && !r->err[0]; ++l) { v_submit(r, p->c[l + 1], l + 1 == VLAYERS); v_wait_router(r, l, M, guess && l); v_route(r, l, M); __sync_synchronize(); VKC(vkSetEvent(r->dv, r->go[l])); }
        v_done(r); for (int l = 0; l < VLAYERS && !r->err[0]; ++l) VKC(vkResetEvent(r->dv, r->go[l]));
        if (!r->err[0]) r->held = 0;
        return;
    }
    for (int l = 0; l < VLAYERS && !r->err[0]; ++l) { v_submit(r, p->c[l], 0); v_wait_router(r, l, M, guess && l); v_route(r, l, M); }
    if (!r->err[0]) { v_submit(r, p->c[VLAYERS], 1); v_done(r); }
}
// MTP layer over M entries: backbone state in row `row` of hy (-1: the last draft's own state) with the token after it. All enter its cache; the last one is drafted.
static inline void v_mtp(LinferVulkan *r, const int32_t *tok, int row, int M, int pos, int draft) {
    int fresh; const int o = M - 1; const VLayer *y = &r->l[VLAYERS]; const uint32_t hid = row < 0 ? r->mhy : r->hy + (uint32_t)row * VHW, sy = r->mhy + (uint32_t)o * VHW, sj = r->inj + (uint32_t)o * VHC;
    v_queue_embedding(r, tok, M); v_drain(&r->io); v_io(r); if (r->err[0]) return;
    v_embedding(r, tok, M, r->hf + r->h_memb); v_set_step(r, pos, 0, 0); VProg *p = v_program(r, V_MTP | M | draft << 8 | (row + 1) << 12, row <= 0 && (M == VCHUNK || M <= VSTEP), &fresh);
    if (fresh) {
        v_begin(r, p); GO(LOADH, M * VH / 64, 1, r->h_memb, r->emb1, (uint32_t)M, 1); BAR(); GO(HNORM, M, 1, r->emb1, r->nemb, 1, VNONE, r->qr / 4, 1, 0); GO(HNORM, M * VHC, 1, hid, r->nhid, VHC, VNONE, r->qh / 4, 1, 0); BAR();
        GEMM(r->fce, 1, r->qr, 32, r->embp, VH); v_gemm(r, r->fch, 1, r->qh, 32, r->mhy, VH, M * VHC, V_TO_S); BAR(); GO(BCAST, M * VH / 64, 1, r->mhy, r->embp, (uint32_t)M); BAR();
        v_hyper_step(r, &y->a, M, r->mhy, r->inj, r->qpl, r->qr); GEMM(y->k, 1, r->qr, 32, r->b32a, 512); GEMM(y->v, 1, r->qr, 32, r->b32b, 512); BAR(); v_keys(r, y, M);
        if (draft) { v_attend(r, y, 1, r->qr + (uint32_t)o * 32 * 36, o, 0); GO(INJECT, VH / 256, 1, sy, r->br, sj, 1); BAR(); v_hyper_step(r, &y->m, 1, sy, r->inj, r->qpl, r->qr); v_gate(r, y, 1); }
        v_end(r); if (draft) { v_begin(r, p); v_experts(r, y->xb, 1, sy); v_logits(r, &r->mix, 1, sy, VDRAFT, V_DRAFT); if (o) GO(COPY, VHW / 64, 1, sy, r->mhy, VHW); v_end(r); }
    }
    if (r->err[0]) return;
    v_submit(r, p->c[0], !draft); if (draft) { v_wait_router(r, VLAYERS, 1, 0); v_route(r, VLAYERS, 1); if (!r->err[0]) v_submit(r, p->c[1], 1); }
    v_done(r);
}

// --- requests -------------------------------------------------------------------------------------------
_Static_assert(VMAXPOS == 2048, "message below");
// A refused request sets `bad` and returns EINVAL; the session stays usable. It submits nothing, except a prompt that is refused between chunks. Errors in `err` stick.
static inline int v_refuse(LinferVulkan *r) { int e = v_leave(r); return e ? e : EINVAL; }
static inline int v_accepts(LinferVulkan *r, const int32_t *t, int n, int len) {
    if (n < 1 || n > VMAXPOS - len) r->bad = "context limit of 2048 tokens";
    for (int i = 0; i < n && !r->bad; ++i) if (t[i] < 0 || t[i] >= VVOCAB) r->bad = "token out of range";
    if (!r->bad && r->guarded) r->bad = v_thermal(r->feed);
    return !r->bad;
}
static inline void v_reset(LinferVulkan *r) { // the queue is idle between requests, so the CPU may clear the states
    r->len = r->verified = r->npend = r->pbase = r->hcount = r->chain = r->mtpos = 0; memset(r->S.p + (size_t)r->plecv * 4, 0, VRING * VHW * 4);
    for (int l = 0; l < VLAYERS; ++l) if (!r->l[l].sa) { memset(r->l[l].st.p + (size_t)r->l[l].rec * 4, 0, 32 * 128 * 128 * 4); memset(r->l[l].st.p + (size_t)r->l[l].cv * 4, 0, VRING * VHW * 4); }
}
// Start over, run the prompt, return the token after it. With `mtp` the drafter's cache is filled as well. If the device gets hot midway the prompt is dropped.
static inline int linfer_vulkan_prefill(LinferVulkan *r, const int32_t *tok, int n, int mtp, int32_t *next) {
    if (v_lock(r)) return v_leave(r);
    r->bad = NULL; if (!v_accepts(r, tok, n, 0)) return v_refuse(r);
    v_reset(r);
    for (int p = 0; p < n && !r->err[0]; p += VCHUNK) {
        const int M = n - p < VCHUNK ? n - p : VCHUNK, k = p + M < n ? M : M - 1; if (p && r->guarded && (r->bad = v_thermal(r->feed))) { r->len = r->hcount = 0; return v_refuse(r); }
        v_run(r, tok + p, M, 0, 0); if (r->err[0]) break;
        *next = (int32_t)r->hi[r->h_out]; r->len += M; r->npend = M > VSTEP ? 0 : r->pbase + M; r->verified = 0; r->hpos = p + M - 1; r->hoff = M - 1; r->hcount = 1; r->chain = 0;
        if (mtp && k) { v_mtp(r, tok + p + 1, 0, k, p, 0); r->mtpos = p + k; }
    }
    return v_leave(r);
}
// Draft the token after `tok`. The first call after a prefill or accept takes the anchor (the next token to verify); later calls take the last draft.
static inline int linfer_vulkan_draft(LinferVulkan *r, int32_t tok, int32_t *next, float *prob) {
    if (v_lock(r)) return v_leave(r);
    int32_t t[VSTEP]; int M = 1; const int first = !r->chain, pos = first ? r->hpos : r->len + r->chain - 1; r->bad = r->verified ? "a step is still open" : r->hcount < 1 || (first && r->mtpos != r->hpos) ? "the drafter is behind" : pos >= VMAXPOS ? "context limit of 2048 tokens" : NULL;
    if (r->bad || !v_accepts(r, &tok, 1, r->len)) return v_refuse(r);
    if (first) { M = r->hcount; memcpy(t, r->hist + r->hpos + 1, 4 * (size_t)(M - 1)); }
    t[M - 1] = tok; v_mtp(r, t, first ? r->hoff : -1, M, pos, 1);
    if (!r->err[0]) { if (first) r->mtpos = r->len; ++r->chain; *next = (int32_t)r->hi[r->h_out]; *prob = r->hf[r->h_out + 1]; }
    return v_leave(r);
}
// Run 1..8 tokens and return the greedy token after each. `logits`, if set, receives n x VVOCAB floats. Must be followed by an accept.
static inline int linfer_vulkan_verify(LinferVulkan *r, const int32_t *tok, int n, int32_t *next, float *logits) {
    if (v_lock(r)) return v_leave(r);
    r->bad = r->verified ? "a step is still open" : !r->len ? "no prompt yet" : n > VSTEP ? "more than 8 tokens in a step" : NULL; if (r->bad || !v_accepts(r, tok, n, r->len)) return v_refuse(r);
    v_run(r, tok, n, 1, logits != NULL);
    if (!r->err[0]) { for (int i = 0; i < n; ++i) next[i] = (int32_t)r->hi[r->h_out + 2 * i]; if (logits) memcpy(logits, r->S.p + (size_t)r->lg * 4, 4ull * n * VVOCAB); }
    return v_leave(r);
}
static inline int linfer_vulkan_accept(LinferVulkan *r, int n) { // keep the first n verified tokens
    if (v_lock(r)) return v_leave(r);
    r->bad = n < 1 || n > r->verified ? "accept without a matching step" : NULL; if (r->bad) return v_refuse(r);
    r->hpos = r->len; r->hoff = 0; r->hcount = n; r->chain = 0; r->len += n; r->npend = r->pbase + n; r->verified = 0; return v_leave(r);
}

static inline LinferVulkan *v_new(void) { LinferVulkan *r = calloc(1, sizeof *r); if (r) { r->mfd = r->efd = -1; r->loading = 1; pthread_mutex_init(&r->mu, NULL); } return r; }
static inline int v_open_files(LinferVulkan *r, const char *model, const char *engram, int flags) {
    struct stat a, b; r->mfd = open(model, O_RDONLY | O_CLOEXEC | flags); if (r->mfd < 0 || fstat(r->mfd, &a)) return v_fail(r, "model: %s", strerror(errno));
    r->efd = open(engram, O_RDONLY | O_CLOEXEC | flags); if (r->efd < 0 || fstat(r->efd, &b)) return v_fail(r, "Engram shard: %s", strerror(errno));
    uint64_t rows = v_hash_tables(r); if ((uint64_t)b.st_size / 4096 < (rows + 59) / 60) return v_fail(r, "Engram shard: too short"); // 60 rows per page
    return v_table(r, (uint64_t)a.st_size) || v_place(r) || v_layers(r) ? EIO : 0;
}
// `rope`: VMAXPOS + 64 rows of 32 (cos, sin) pairs. `cache_mib`: expert cache. `driver`: loader or driver library. `guard`: thermal status file,
// or "off" for no guard at all. `ahead`: queue-ahead. `guess`: prefetch. On error *out still holds the message.
static inline int linfer_vulkan_open(LinferVulkan **out, const char *model, const char *engram, const float *rope, int cache_mib, const char *driver, const char *guard, int ahead, int guess) {
    LinferVulkan *r = *out = v_new(); const char *why; if (!r) return ENOMEM;
    r->ahead = ahead; r->guess = guess;
    if (cache_mib < VMIN_MIB || cache_mib > VMAX_MIB) return v_fail(r, "expert cache must be %d to %d MiB", VMIN_MIB, VMAX_MIB);
    if (!guard || !*guard) return v_fail(r, "no guard: name the thermal status file, or off");
    if (v_open_files(r, model, engram, O_DIRECT)) return EIO; // every tensor is checked before the driver is loaded
    if ((r->guarded = strcmp(guard, "off") != 0)) {
        if (snprintf(r->feed_path, sizeof r->feed_path, "%s", guard) >= (int)sizeof r->feed_path) return v_fail(r, "thermal status path is too long");
        r->feed = r->feed_path; if ((why = v_thermal(r->feed)) || (why = v_guard_open(&r->guard, "/proc"))) return v_fail(r, "%s", why);
    }
    pthread_mutex_lock(&r->mu); if (r->guarded) { if (pthread_create(&r->watcher, NULL, v_watch, r)) { v_fail(r, "no thread for the guard"); return v_leave(r); } r->watching = 1; }
    uint64_t need = r->sused * 4 + r->hused * 4 + ((uint64_t)cache_mib << 20); for (int c = 0; c < VPIECES; ++c) need += r->wused[c];
    for (int l = 0; l <= VLAYERS; ++l) need += r->l[l].st.n;
    if (!(r->lib = dlopen(driver, RTLD_NOW | RTLD_LOCAL))) { v_fail(r, "Vulkan library: %.120s", dlerror()); return v_leave(r); }
    PFN_vkGetInstanceProcAddr gi; *(void **)&gi = dlsym(r->lib, "vkGetInstanceProcAddr"); if (!gi) *(void **)&gi = dlsym(r->lib, "vk_icdGetInstanceProcAddr");
    if (!gi) v_fail(r, "not a Vulkan library"); else v_device(r, gi);
    if (!r->err[0] && r->guarded && (why = v_make_room(&r->guard, (long)(need >> 20) + 100))) v_fail(r, "%s", why);
    int slots, extra; v_slots(r, cache_mib, &slots, &extra); if (!r->err[0]) { if (v_pager_open(&r->io, (VLAYERS + 1) * VNE, slots, VLAYERS * VNE, extra)) v_io(r); else r->io.stop = &r->stop; }
    if (!r->err[0] && posix_memalign((void **)&r->pages, 4096, (size_t)VCHUNK * (VEBUF + 16 * 4096))) { r->pages = NULL; v_fail(r, "out of memory"); }
    if (!r->err[0] && !v_buffers(r)) {
        pthread_t th[8]; int n = 0; while (n < 8 && !pthread_create(&th[n], NULL, v_loader, r)) ++n;
        if (!n) v_loader(r);
        while (n) pthread_join(th[--n], NULL);
        if (r->load_failed) v_fail(r, "model: cannot read the dense weights");
        for (int p = 0; p < VMAXPOS; ++p) for (int k = 0; k < 32; ++k) { r->hf[r->h_trig + p * 64 + k] = rope[64 * p + 2 * k]; r->hf[r->h_trig + p * 64 + 32 + k] = rope[64 * p + 2 * k + 1]; }
        v_pipelines(r); v_check_stop(r);
    }
    __atomic_store_n(&r->loading, 0, __ATOMIC_RELEASE); return v_leave(r);
}
#undef GO
#undef BAR
#undef GEMM
#undef VKC
#undef V_INFO
#endif
