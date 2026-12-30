/* The host side of vulkan/ against a scripted driver: no GPU, no model. Covers container bounds, direct reads and the expert
   cache, routing with NaN, step positions, rejected drafts, refused requests, driver errors, lost devices, reads that never finish and the guards. */
#define _GNU_SOURCE
#include "../vulkan/resident.h"

const char *__asan_default_options(void); const char *__asan_default_options(void) { return "allocator_may_return_null=1"; } /* for the case where memory runs out */
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s [%s | %s]\n", __FILE__, __LINE__, #x, r ? r->err : "", r && r->bad ? r->bad : ""); exit(1); } } while (0)
static LinferVulkan *r;
typedef struct { int pos, np, flush; } Seen;
static Seen seen[1 << 16];
static void put_file(const char *path, const char *text);
static VkQueueFlags family = 7 | VK_QUEUE_SPARSE_BINDING_BIT; static uint32_t group_x = 1024, group_y = 1024; static uint64_t placed = 4096;
static int ahead, guess, foreign, hot_at, nseen, submits, live, sparse, fail_submit, lost_event, nan_routes, piece = -1, layers_bound, dispatches; static uint32_t push[20], rnd = 1; static int32_t reply[VSTEP]; static float prob = .75f;

/* --- scripted driver ------------------------------------------------------------------------------------------------------- */
typedef struct { size_t n; void *p; } Mem;
#define H(T) (T)(uintptr_t)(++live, handles += 64)
static uintptr_t handles = 4096;
#define F(R, n, ...) static VKAPI_ATTR R VKAPI_CALL f_##n(__VA_ARGS__)
#define U (void)
F(VkResult, vkCreateInstance, const VkInstanceCreateInfo *c, const VkAllocationCallbacks *a, VkInstance *o) { U a; CHECK(c->pApplicationInfo); *o = H(VkInstance); return 0; }
F(void, vkDestroyInstance, VkInstance i, const VkAllocationCallbacks *a) { U i; U a; --live; }
F(VkResult, vkEnumeratePhysicalDevices, VkInstance i, uint32_t *n, VkPhysicalDevice *d) { U i; *n = 1; *d = (VkPhysicalDevice)(uintptr_t)64; return VK_INCOMPLETE; }
F(void, vkGetPhysicalDeviceProperties, VkPhysicalDevice d, VkPhysicalDeviceProperties *p) { U d; memset(p, 0, sizeof *p); p->apiVersion = VK_API_VERSION_1_3; p->limits.maxPerStageDescriptorStorageBuffers = 64; p->limits.maxComputeWorkGroupInvocations = 1024; p->limits.maxComputeSharedMemorySize = 32768; p->limits.maxStorageBufferRange = 1u << 27; p->limits.maxComputeWorkGroupSize[0] = group_x; p->limits.maxComputeWorkGroupSize[1] = group_y; }
F(void, vkGetPhysicalDeviceQueueFamilyProperties, VkPhysicalDevice d, uint32_t *n, VkQueueFamilyProperties *q) { U d; CHECK(*n == 1); memset(q, 0, sizeof *q); q->queueCount = 1; q->queueFlags = family; }
F(void, vkGetPhysicalDeviceProperties2, VkPhysicalDevice d, VkPhysicalDeviceProperties2 *p) {
    U d; VkPhysicalDeviceDriverProperties *q = p->pNext; if (q->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES) q->driverID = foreign ? VK_DRIVER_ID_MESA_LLVMPIPE : VK_DRIVER_ID_MESA_TURNIP;
    else { CHECK(sparse && q->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT); ((VkPhysicalDeviceMapMemoryPlacedPropertiesEXT *)p->pNext)->minPlacedMemoryMapAlignment = placed; } }
F(void, vkGetPhysicalDeviceMemoryProperties, VkPhysicalDevice d, VkPhysicalDeviceMemoryProperties *p) { U d; memset(p, 0, sizeof *p); p->memoryTypeCount = 3; p->memoryTypes[0].propertyFlags = 1; p->memoryTypes[1].propertyFlags = 7; p->memoryTypes[2].propertyFlags = 15; }
F(void, vkGetPhysicalDeviceFeatures2, VkPhysicalDevice d, VkPhysicalDeviceFeatures2 *f) { U d; f->features.shaderStorageBufferArrayDynamicIndexing = 1; f->features.sparseBinding = 1; VkPhysicalDeviceVulkan13Features *g = f->pNext; g->shaderIntegerDotProduct = 1; if (g->pNext) ((VkPhysicalDeviceMapMemoryPlacedFeaturesEXT *)g->pNext)->memoryMapPlaced = 1; }
F(VkResult, vkEnumerateDeviceExtensionProperties, VkPhysicalDevice d, const char *l, uint32_t *n, VkExtensionProperties *p) { U d; U l; *n = sparse ? 2 : 0; if (p && sparse) { strcpy(p[0].extensionName, "VK_KHR_map_memory2"); strcpy(p[1].extensionName, "VK_EXT_map_memory_placed"); } return 0; }
F(VkResult, vkCreateDevice, VkPhysicalDevice d, const VkDeviceCreateInfo *c, const VkAllocationCallbacks *a, VkDevice *o) { U d; U a; CHECK(c->enabledExtensionCount == (sparse && placed == 4096 && family & VK_QUEUE_SPARSE_BINDING_BIT ? 2 : 0)); *o = H(VkDevice); return 0; }
F(void, vkDestroyDevice, VkDevice d, const VkAllocationCallbacks *a) { U d; U a; --live; }
static uint64_t is_set, waiting, waits_for[1 << 16]; /* bit l: go[l] is set; submitted layers wait for go[l]; by command buffer */
static int go_index(VkEvent e) { int l = 0; while (l < VLAYERS && r->go[l] != e) ++l; return l; }
F(VkResult, vkDeviceWaitIdle, VkDevice d) { U d; CHECK(!(waiting & ~is_set)); waiting = 0; return 0; } /* else it would never return */
F(void, vkGetDeviceQueue, VkDevice d, uint32_t f, uint32_t i, VkQueue *q) { U d; U f; U i; *q = (VkQueue)(uintptr_t)64; }
F(VkResult, vkCreateBuffer, VkDevice d, const VkBufferCreateInfo *c, const VkAllocationCallbacks *a, VkBuffer *o) { U d; U a; CHECK(c->size && c->size <= 1u << 27); Mem *m = calloc(1, sizeof *m); CHECK(m); m->n = c->size; ++live; *o = (VkBuffer)m; return 0; }
F(void, vkDestroyBuffer, VkDevice d, VkBuffer b, const VkAllocationCallbacks *a) { U d; U a; free((void *)b); --live; }
F(void, vkGetBufferMemoryRequirements, VkDevice d, VkBuffer b, VkMemoryRequirements *q) { U d; *q = (VkMemoryRequirements){ (((Mem *)b)->n + 4095) & ~4095ull, 4096, 7 }; }
F(VkResult, vkAllocateMemory, VkDevice d, const VkMemoryAllocateInfo *c, const VkAllocationCallbacks *a, VkDeviceMemory *o) { U d; U a; CHECK(c->memoryTypeIndex == 1 || c->memoryTypeIndex == 2); Mem *m = calloc(1, sizeof *m); CHECK(m); m->n = c->allocationSize; ++live; *o = (VkDeviceMemory)m; return 0; }
F(void, vkFreeMemory, VkDevice d, VkDeviceMemory h, const VkAllocationCallbacks *a) { U d; U a; Mem *m = (Mem *)h; if (m->p && !sparse) munmap(m->p, m->n); free(m); --live; }
F(VkResult, vkBindBufferMemory, VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o) { U d; CHECK(b && m && !o); return 0; }
static void *mem_at(void *at, size_t n) { void *p = mmap(at, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | (at ? MAP_FIXED : 0), -1, 0); CHECK(p != MAP_FAILED); return p; }
F(VkResult, vkMapMemory, VkDevice d, VkDeviceMemory h, VkDeviceSize o, VkDeviceSize n, VkMemoryMapFlags f, void **p) { U d; U o; U n; U f; Mem *m = (Mem *)h; *p = m->p = mem_at(NULL, m->n); return 0; }
F(VkResult, vkMapMemory2KHR, VkDevice d, const VkMemoryMapInfoKHR *i, void **p) { U d; Mem *m = (Mem *)i->memory; *p = m->p = mem_at(((const VkMemoryMapPlacedInfoEXT *)i->pNext)->pPlacedAddress, (m->n + 4095) & ~4095ul); return 0; }
F(VkResult, vkQueueBindSparse, VkQueue q, uint32_t n, const VkBindSparseInfo *i, VkFence f) { U q; U f; CHECK(sparse && n == 1); uint64_t at = 0; const VkSparseBufferMemoryBindInfo *b = i->pBufferBinds; for (uint32_t k = 0; k < b->bindCount; ++k) { CHECK(b->pBinds[k].resourceOffset == at && b->pBinds[k].size <= 2 << 20); at += b->pBinds[k].size; } CHECK(at >= ((Mem *)b->buffer)->n); return 0; }
F(VkResult, vkCreateShaderModule, VkDevice d, const VkShaderModuleCreateInfo *c, const VkAllocationCallbacks *a, VkShaderModule *o) { U d; U a; CHECK(c->codeSize > 100 && c->pCode[0] == 0x07230203); *o = H(VkShaderModule); return 0; }
F(VkResult, vkCreateDescriptorSetLayout, VkDevice d, const VkDescriptorSetLayoutCreateInfo *c, const VkAllocationCallbacks *a, VkDescriptorSetLayout *o) { U d; U a; U c; *o = H(VkDescriptorSetLayout); return 0; }
F(VkResult, vkCreatePipelineLayout, VkDevice d, const VkPipelineLayoutCreateInfo *c, const VkAllocationCallbacks *a, VkPipelineLayout *o) { U d; U a; CHECK(c->setLayoutCount == 2); *o = H(VkPipelineLayout); return 0; }
F(VkResult, vkCreateComputePipelines, VkDevice d, VkPipelineCache x, uint32_t n, const VkComputePipelineCreateInfo *c, const VkAllocationCallbacks *a, VkPipeline *o) { U d; U x; U a; CHECK(n == 1 && c->stage.module); *o = H(VkPipeline); return 0; }
F(VkResult, vkCreateDescriptorPool, VkDevice d, const VkDescriptorPoolCreateInfo *c, const VkAllocationCallbacks *a, VkDescriptorPool *o) { U d; U a; U c; *o = H(VkDescriptorPool); return 0; }
F(VkResult, vkAllocateDescriptorSets, VkDevice d, const VkDescriptorSetAllocateInfo *c, VkDescriptorSet *o) { static uintptr_t n = 64; U d; U c; *o = (VkDescriptorSet)(n += 64); return 0; }
F(void, vkUpdateDescriptorSets, VkDevice d, uint32_t n, const VkWriteDescriptorSet *w, uint32_t m, const VkCopyDescriptorSet *c) { U d; U m; U c; CHECK(n == 1 && w->dstSet && w->pBufferInfo->buffer); }
F(VkResult, vkCreateCommandPool, VkDevice d, const VkCommandPoolCreateInfo *c, const VkAllocationCallbacks *a, VkCommandPool *o) { U d; U a; U c; *o = H(VkCommandPool); return 0; }
F(VkResult, vkCreateFence, VkDevice d, const VkFenceCreateInfo *c, const VkAllocationCallbacks *a, VkFence *o) { U d; U a; U c; *o = H(VkFence); return 0; }
F(VkResult, vkCreateEvent, VkDevice d, const VkEventCreateInfo *c, const VkAllocationCallbacks *a, VkEvent *o) { U d; U a; U c; *o = H(VkEvent); return 0; }
#define DESTROY(n, T) F(void, n, VkDevice d, T h, const VkAllocationCallbacks *a) { U d; U a; CHECK(h); --live; }
DESTROY(vkDestroyShaderModule, VkShaderModule) DESTROY(vkDestroyDescriptorSetLayout, VkDescriptorSetLayout) DESTROY(vkDestroyPipelineLayout, VkPipelineLayout) DESTROY(vkDestroyPipeline, VkPipeline)
DESTROY(vkDestroyDescriptorPool, VkDescriptorPool) DESTROY(vkDestroyCommandPool, VkCommandPool) DESTROY(vkDestroyFence, VkFence) DESTROY(vkDestroyEvent, VkEvent)
static int commands;
F(VkResult, vkAllocateCommandBuffers, VkDevice d, const VkCommandBufferAllocateInfo *c, VkCommandBuffer *o) { static uintptr_t n = 64; U d; U c; ++commands; *o = (VkCommandBuffer)(n += 64); return 0; }
F(void, vkFreeCommandBuffers, VkDevice d, VkCommandPool p, uint32_t n, const VkCommandBuffer *c) { U d; U p; CHECK(n && c[0]); commands -= (int)n; }
F(VkResult, vkBeginCommandBuffer, VkCommandBuffer c, const VkCommandBufferBeginInfo *i) { U c; U i; piece = -1; layers_bound = 0; return 0; }
F(VkResult, vkEndCommandBuffer, VkCommandBuffer c) { U c; return 0; }
static int kernel, experts[2]; static long scanned;
F(void, vkCmdBindPipeline, VkCommandBuffer c, VkPipelineBindPoint b, VkPipeline p) { U c; U b; for (kernel = 0; r->k[kernel] != p;) ++kernel; }
F(void, vkCmdBindDescriptorSets, VkCommandBuffer c, VkPipelineBindPoint b, VkPipelineLayout l, uint32_t s, uint32_t n, const VkDescriptorSet *d, uint32_t m, const uint32_t *o) { U c; U b; U l; U m; U o; CHECK(n == 1); if (s) layers_bound = 1; else for (piece = 0; r->ws[piece] != *d;) ++piece; }
F(void, vkCmdPushConstants, VkCommandBuffer c, VkPipelineLayout l, VkShaderStageFlags f, uint32_t o, uint32_t n, const void *p) { U c; U l; U f; CHECK(!o && n <= 80); memcpy(push, p, n); }
F(void, vkCmdDispatch, VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) { /* every matrix product stays inside its weight buffer and its destination */
    U c; ++dispatches; CHECK(x && y && z == 1 && x < 65536 && y < 65536 && piece >= 0);
    if (kernel == VP_DELTA || kernel == VP_KV || kernel == VP_ATTN) CHECK(layers_bound);
    if (kernel == VP_EXPERT2 || kernel == VP_EXPERT3) { CHECK(push[3] ? push[0] == VH && push[6] == v_gu(kernel == VP_EXPERT2 ? 2 : 3) / 8 : push[0] == 2 * VEI && !push[6]); ++experts[kernel == VP_EXPERT3]; }
    if (kernel == VP_HSCAN + 4 || (kernel >= VP_HSCAN && kernel < VP_HSCAN + 4) || kernel == VP_HLIST) { const uint32_t t = kernel == VP_HLIST ? 256 : 64; CHECK(piece >= 0 && x == (push[1] + t - 1) / t && push[2] % 64 == 0 && push[2] + push[1] <= VVOCAB && r->wused[piece] == (uint64_t)push[1] / 64 * 32 * VST); scanned += kernel != VP_HLIST ? push[1] : 0; return; }
    if (kernel < VP_GEMM) return;
    const uint32_t tile = push[2] * (kernel >= VP_SPLIT ? VST / 16 : kernel >= VP_GEMM + 15 ? 264 : 136), rows = push[1], M = push[8]; CHECK(rows && x == (rows + 63) / 64 && ((uint64_t)push[0] + (uint64_t)x * tile) * 16 <= r->wused[piece]);
    CHECK((push[3] + (uint64_t)M * push[4] * 9) * 4 <= r->sused); if (push[11] == V_TO_LAYER) CHECK(layers_bound && push[7]); else CHECK((uint64_t)push[5] + (M - 1) * push[6] + rows <= (push[11] ? r->hused : r->sused));
}
F(void, vkCmdDispatchIndirect, VkCommandBuffer c, VkBuffer b, VkDeviceSize o) { U c; ++dispatches; CHECK(kernel == VP_HEXACT && b == r->S.b && o == push[11] * 4ull && o + 16 <= r->S.n && r->wused[piece] == (uint64_t)push[1] / 64 * 32 * VST); }
static void settled(void) { /* before the GPU may use them: without prefetch no read is running, with it none into a slot that the last routing chose */
    if (!r->guess) { CHECK(!r->io.inflight); return; }
    const uint32_t n = v_xsize(r->xb_max), per = VBANK / n; for (int k = 0; k < r->verified * VTK; ++k) { const uint32_t *o = r->hi + r->h_sel + 2 * k; if (o[0] < VBANKS - !!r->io.extra) CHECK(!r->io.busy[o[0] * per + o[1] / (n / 8)]); }
}
F(void, vkCmdWaitEvents, VkCommandBuffer c, uint32_t n, const VkEvent *e, VkPipelineStageFlags a, VkPipelineStageFlags b, uint32_t k, const VkMemoryBarrier *m, uint32_t x, const VkBufferMemoryBarrier *y, uint32_t z, const VkImageMemoryBarrier *w) { U a; U b; U m; U x; U y; U z; U w; CHECK(ahead && n == 1 && k == 1 && go_index(*e) < VLAYERS); waits_for[(uintptr_t)c / 64 & 65535] = 1ull << go_index(*e); }
static int fail_set_event;
F(VkResult, vkSetEvent, VkDevice d, VkEvent e) { U d; if (fail_set_event) return VK_ERROR_DEVICE_LOST; CHECK(ahead && go_index(e) < VLAYERS); settled(); is_set |= 1ull << go_index(e); return 0; }
F(void, vkCmdPipelineBarrier, VkCommandBuffer c, VkPipelineStageFlags a, VkPipelineStageFlags b, VkDependencyFlags f, uint32_t n, const VkMemoryBarrier *m, uint32_t x, const VkBufferMemoryBarrier *y, uint32_t z, const VkImageMemoryBarrier *w) { U c; U a; U b; U f; U m; U x; U y; U z; U w; CHECK(n == 1); }
F(void, vkCmdSetEvent, VkCommandBuffer c, VkEvent e, VkPipelineStageFlags s) { U c; U s; CHECK(e == r->ev || (r->guess && e == r->pe)); }
F(VkResult, vkResetFences, VkDevice d, uint32_t n, const VkFence *f) { U d; U n; U f; return 0; }
F(VkResult, vkWaitForFences, VkDevice d, uint32_t n, const VkFence *f, VkBool32 a, uint64_t t) { U d; U n; U f; U a; CHECK(t && !(waiting & ~is_set)); waiting = 0; return 0; }
F(VkResult, vkQueueSubmit, VkQueue q, uint32_t n, const VkSubmitInfo *s, VkFence f) {
    U q; U f; CHECK(n == 1 && s->pCommandBuffers[0]); settled(); ++submits; if (fail_submit && !--fail_submit) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    { uint64_t w = waits_for[(uintptr_t)s->pCommandBuffers[0] / 64 & 65535]; CHECK(!(w & is_set)); waiting |= w; }
    if (submits == hot_at) put_file("feed", "3 40\n");
    seen[nseen++ & 65535] = (Seen){ (int)r->hi[0], (int)r->hi[1], (int)r->hi[2] };
    for (int i = 0; i < VCHUNK * VNE; ++i) { rnd = rnd * 1664525 + 1013904223; r->hf[r->h_rl + i] = nan_routes && !(rnd >> 29) ? NAN : (float)(rnd >> 31) * 1.5f - (float)(i % VNE); } /* few different experts, or every step reads gigabytes */
    for (int i = 0; r->guess && i < 2 * VSTEP * VNE; ++i) { rnd = rnd * 1664525 + 1013904223; r->hf[r->h_gl + i] = nan_routes && !(rnd >> 29) ? NAN : (float)(rnd >> 31) * 1.5f - (float)(i % VNE); }
    for (int i = 0; i < VSTEP; ++i) r->hi[r->h_out + 2 * i] = (uint32_t)reply[i];
    r->hf[r->h_out + 1] = prob; if (s->pCommandBuffers[0] == r->prog[0].c[0]) r->hi[r->h_out + 1] = 0; return 0;
}
F(VkResult, vkQueueWaitIdle, VkQueue q) { U q; return 0; }
static int polls;
F(VkResult, vkGetEventStatus, VkDevice d, VkEvent e) { U d; if (r->guess && !lost_event && e == r->ev && ++polls % 8) return VK_EVENT_RESET; return lost_event ? VK_ERROR_DEVICE_LOST : VK_EVENT_SET; }
F(VkResult, vkResetEvent, VkDevice d, VkEvent e) { U d; if (ahead && go_index(e) < VLAYERS) { CHECK(!waiting); is_set &= ~(1ull << go_index(e)); } return 0; }
static const char *hidden; /* entry point that the driver lacks */
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL entry(VkInstance i, const char *n) {
    U i; if (hidden && !strcmp(n, hidden)) return NULL;
#define X(f) if (!strcmp(n, #f)) return (PFN_vkVoidFunction)f_##f;
    X(vkCreateInstance) X(vkMapMemory2KHR) VDEVICE(X)
#undef X
    return NULL;
}

/* --- files ----------------------------------------------------------------------------------------------------------------- */
static void put(uint8_t *p, uint64_t v, int n) { memcpy(p, &v, n); }
static uint8_t head[1 << 20]; static uint64_t at; static int nt;
static int mixed, hetero; /* mixed: 2-bit backbone + 3-bit drafter; hetero: mixed 2-bit and 3-bit backbone layers + 3-bit drafter */
static void tensor(const char *name, int bits, int rows, int cols) { /* appended to the one bank, which starts at 1 MiB; every fourth tensor is only 16-byte aligned unless it holds experts */
    uint8_t *t = head + 96 + 128 * nt++; uint64_t n = bits ? ((uint64_t)rows + 63) / 64 * ((cols + 63) / 64) * (512 * bits + 128) : 4ull * rows * cols; if (bits == 2 || bits == 3 || nt % 4) at = (at + 4095) & ~4095ull;
    strcpy((char *)t, name); put(t + 68, bits == 2 ? 0 : bits == 3 ? 1 : bits == 4 ? 2 : bits == 8 ? 3 : 6, 2); put(t + 72, bits && bits < 8 && strcmp(name, "tok_embd") ? 64 : 0, 4); put(t + 76, rows, 4); put(t + 80, cols, 4); put(t + 84, 7, 4); put(t + 88, at, 8); put(t + 96, n, 8); at = (at + n + 15) & ~15ull;
}
#define T(s, ...) do { char n_[64]; snprintf(n_, sizeof n_, "%s%s", b, s); tensor(n_, __VA_ARGS__); } while (0)
static void hyper(const char *b, int inj) { T(".norm", 0, 1, VHW); T(".down", 8, 256, VHW); T(".up", (mixed || hetero) && strncmp(b, "mtp", 3) ? 4 : 8, VHW, 256); if (inj) T(".inj", 8, 4, VHW); }
static void model(const char *path, const char *skip) { /* the whole manifest over a sparse file; `skip` gets a wrong shape */
    memset(head, 0, sizeof head); at = 0; nt = 0; put(head + 16, 1, 4); put(head + 64, 7, 4); put(head + 80, 1 << 20, 8); tensor("tok_embd", 4, VVOCAB, VH); tensor("lm_head", 8, VVOCAB, VH); hyper("hc_mix", 0); hyper("mtp.mix", 0);
    for (int l = 0; l <= VLAYERS; ++l) { char b[32], c[48]; if (l < VLAYERS) snprintf(b, sizeof b, "b.%d", l); else strcpy(b, "mtp.l");
        snprintf(c, sizeof c, "%s.ahc", b); hyper(c, 1); snprintf(c, sizeof c, "%s.mhc", b); hyper(c, 1);
        T(".moe.gate", 8, VNE, VH); T(".moe.sh_w", 8, 1, VH); T(".moe.sh_g", 4, VEI, VH); T(".moe.sh_u", 4, VEI, VH); T(".moe.sh_d", 4, VH, VEI); const int xb = hetero ? (l == VLAYERS || l % 4 == 0 ? 3 : 2) : (mixed && l < VLAYERS ? 2 : 3); T(".moe.exp_gu", xb, VNE * 2 * VEI, VH); T(".moe.exp_dn", xb, VNE * VH, VEI);
        if (l % 4 == 3 || l == VLAYERS) { T(".sa.q", 4, VHW, VH); T(".sa.k", 4, 512, VH); T(".sa.v", 4, 512, VH); T(".sa.o", 4, VH, 4096); T(".sa.qn", 0, 1, 256); T(".sa.kn", 0, 1, 256); }
        else { T(".dn.qkv", 4, VHW, VH); T(".dn.z", 4, 4096, VH); T(".dn.a", 8, 32, VH); T(".dn.b", 8, 32, VH); T(".dn.out", 4, VH, 4096); T(".dn.conv", 0, 4, VHW); T(".dn.alog", 0, 1, 32); T(".dn.dtb", 0, 1, 32); T(".dn.norm", 0, 1, 128); } }
    { const char *b = "mtp"; T(".fc_emb", 4, VH, VH); T(".fc_hid", 4, VH, VH); T(".n_emb", 0, 1, VH); T(".n_hid", 0, 1, VHW); b = "b.1.ple"; T(".k_proj", 4, VHW, VH); T(".v_proj", 4, VH, VH); T(".n_key", 0, 1, VHW); T(".n_qry", 0, 1, VHW); T(".n_cnv", 0, 1, VHW); T(".conv", 0, 4, VHW); }
    put(head + 20, nt, 4); for (int i = 0; skip && i < nt; ++i) if (!strcmp((char *)head + 96 + 128 * i, skip)) { uint32_t rows; memcpy(&rows, head + 96 + 128 * i + 76, 4); put(head + 96 + 128 * i + 76, rows > 64 ? rows - 64 : rows + 1, 4); skip = NULL; }
    CHECK(!skip); int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600); CHECK(fd >= 0 && pwrite(fd, head, sizeof head, 0) == (ssize_t)sizeof head && !ftruncate(fd, (off_t)(((1 << 20) + at + 8191) & ~4095ull))); close(fd);
}
static int table(int edit) { /* one bank, one 64x64 4-bit tensor (2176 bytes) at file offset 4096 */
    static uint8_t f[8192]; memset(f, 0, sizeof f); uint8_t *b = f + 64, *t = f + 96; put(f + 16, 1, 4); put(f + 20, 1, 4); put(b, 7, 4); put(b + 16, 4096, 8);
    memcpy(t, "x", 2); put(t + 68, 2, 2); put(t + 72, 64, 4); put(t + 76, 64, 4); put(t + 80, 64, 4); put(t + 84, 7, 4); put(t + 88, 0, 8); put(t + 96, 2176, 8);
    switch (edit) {
        case 1: put(f + 16, 5000, 4); break;           /* too many banks */
        case 2: put(f + 20, 4097, 4); break;           /* too many tensors */
        case 3: put(t + 84, 8, 4); break;              /* unknown bank */
        case 4: put(t + 88, 4096, 8); break;           /* runs past the file */
        case 5: put(t + 88, UINT64_MAX - 7, 8); break; /* offset wraps */
        case 6: put(t + 76, 128, 4); break;            /* payload shorter than its tiles */
        case 7: put(b + 16, UINT64_MAX - 3, 8); break; /* bank wraps */
        case 8: put(t + 76, 0, 4); break;              /* no rows */
        case 9: put(b + 16, 4088, 8); break;           /* unaligned */
        case 10: put(t + 76, INT32_MAX, 4); break;     /* tile count near overflow */
        case 11: put(t + 68, 9, 2); break;             /* unknown format */
        case 12: put(t + 80, UINT32_MAX, 4); break;    /* negative columns */
        default: break;
    }
    int fd = open("table", O_RDWR | O_CREAT | O_TRUNC, 0600); CHECK(fd >= 0 && write(fd, f, sizeof f) == (ssize_t)sizeof f); r = v_new(); CHECK(r); r->mfd = fd; v_table(r, sizeof f); int bad = r->err[0] != 0;
    if (!bad) { CHECK(r->nt == 1 && v_find(r, "x", "") && !v_find(r, "y", "")); CHECK(!v_place(r) && !v_mat(r, "x", "", 4, 64, 64).w && !r->err[0]); r->t[0].had = 0; v_mat(r, "x", "", 4, 64, 64); CHECK(strstr(r->err, "4 bits, rotated")); r->t[0].had = 64; r->err[0] = 0; v_mat(r, "x", "", 8, 64, 64); CHECK(r->err[0]); }
    CHECK(!linfer_vulkan_close(r)); r = NULL; return bad;
}
static const char *file = "model";
static void fresh(int with_sparse, int mib) { /* a session without its dense weights */
    if (r) CHECK(!linfer_vulkan_close(r) && !live);
    commands = nseen = submits = fail_submit = lost_event = nan_routes = 0; sparse = with_sparse; is_set = waiting = 0; r = v_new(); CHECK(r); r->ahead = ahead; r->guess = guess; CHECK(!v_open_files(r, file, "engram", 0)); pthread_mutex_lock(&r->mu); CHECK(!v_device(r, entry) && r->sparse == with_sparse);
    int slots, extra; v_slots(r, mib, &slots, &extra); CHECK(slots * (uint64_t)v_xsize(r->l[0].xb) + extra * (uint64_t)v_xsize(3) <= (uint64_t)mib << 20);
    CHECK(!v_pager_open(&r->io, (VLAYERS + 1) * VNE, slots, VLAYERS * VNE, extra) && !posix_memalign((void **)&r->pages, 4096, (size_t)VCHUNK * (VEBUF + 16 * 4096))); r->io.stop = &r->stop; CHECK(!v_buffers(r) && !v_pipelines(r)); r->loading = 0; CHECK(!v_leave(r));
}

/* --- cases ----------------------------------------------------------------------------------------------------------------- */
static void put_file(const char *path, const char *text) { FILE *f = fopen(path, "w"); CHECK(f && fputs(text, f) >= 0 && !fclose(f)); }
static void proc(double some, double full, long out, long mib) { char b[256]; mkdir("proc", 0700); mkdir("proc/pressure", 0700); snprintf(b, sizeof b, "some avg10=0.00 total=%.0f\nfull avg10=0.00 total=%.0f\n", some * 1e3, full * 1e3); put_file("proc/pressure/memory", b);
    snprintf(b, sizeof b, "pswpin 5\npswpout %ld\n", out); put_file("proc/vmstat", b); snprintf(b, sizeof b, "MemTotal: 1 kB\nMemFree: 2 kB\nMemAvailable: %ld kB\n", mib * 1024); put_file("proc/meminfo", b); }
static void guards(void) {
    VGuard g; const char *w; proc(0, 0, 10, 4000); CHECK(!v_guard_open(&g, "proc") && v_guard_open(&g, "absent")); CHECK(!v_guard_open(&g, "proc"));
#define RUN(n, some, full, out, mib, load) do { w = NULL; for (int i = 1; i <= (n) && !w; ++i) { proc((some) * i, (full) * i, 10 + (long)(out) * i, mib); w = v_guard_sample(&g, load); } } while (0)
    RUN(40, 15, 10, 60, 1850, 0); CHECK(!w); CHECK(!v_guard_open(&g, "proc")); RUN(10, 25, 0, 0, 4000, 0); CHECK(w && strstr(w, "100 ms")); CHECK(!v_guard_open(&g, "proc")); RUN(10, 25, 0, 0, 900, 1); CHECK(!w);
    CHECK(!v_guard_open(&g, "proc")); RUN(10, 40, 35, 0, 4000, 1); CHECK(w && strstr(w, "150 ms")); CHECK(!v_guard_open(&g, "proc")); RUN(1, 0, 0, 0, 1849, 0); CHECK(w && strstr(w, "1850")); proc(0, 0, 10, 4000);
    CHECK(!v_guard_open(&g, "proc")); RUN(25, 0, 0, 100, 4000, 0); CHECK(!w); CHECK(!v_guard_open(&g, "proc")); RUN(27, 0, 0, 100, 4000, 0); CHECK(w && strstr(w, "swapping"));
    put_file("proc/vmstat", "x 1\n"); CHECK(v_guard_sample(&g, 0)); proc(0, 0, 10, 4000);
    CHECK(strstr(v_thermal("absent"), "missing")); put_file("feed", "2 38.5\n"); CHECK(!v_thermal("feed")); put_file("feed", "3 40\n"); CHECK(strstr(v_thermal("feed"), "status 3")); put_file("feed", "hot\n"); CHECK(strstr(v_thermal("feed"), "readable"));
    put_file("feed", "0 30\n"); struct timespec old[2] = { { time(NULL) - 60, 0 }, { time(NULL) - 60, 0 } }; CHECK(!utimensat(AT_FDCWD, "feed", old, 0) && strstr(v_thermal("feed"), "older"));
}
static void routes(void) {
    float x[VNE], w[VTK]; int ix[VTK]; rnd = 7;
    for (int c = 0; c < 4000; ++c) { for (int i = 0; i < VNE; ++i) { rnd = rnd * 1664525 + 1013904223; int k = rnd >> 28; x[i] = k < c % 17 ? NAN : k == 15 ? INFINITY : k == 14 ? -INFINITY : (float)(rnd >> 12 & 255); }
        v_top8(x, ix, w); for (int i = 0; i < VTK; ++i) { CHECK(ix[i] >= 0 && ix[i] < VNE); for (int j = 0; j < i; ++j) CHECK(ix[i] != ix[j]); }
        float s = 0; for (int i = 0; i < VTK; ++i) { CHECK(w[i] >= 0 && (!i || w[i] <= w[i - 1]) && (!isnan(x[ix[i]]) || c % 17 > 8)); s += w[i]; } CHECK(fabsf(s - 1) < 1e-6f); }
    for (int i = 0; i < VNE; ++i) x[i] = i < 8 ? NAN : (float)i;
    v_top8(x, ix, w); for (int i = 0; i < VTK; ++i) CHECK(ix[i] == 255 - i && w[i] > 0); /* NaN in front ranks last */
    for (int i = 0; i < VNE; ++i) x[i] = NAN;
    v_top8(x, ix, w); for (int i = 0; i < VTK; ++i) CHECK(ix[i] == i && w[i] == .125f);
    for (int i = 0; i < VNE; ++i) x[i] = (float)(i % 100);
    v_top8(x, ix, w); CHECK(ix[0] == 99 && ix[1] == 199 && ix[2] == 98 && ix[7] == 196); float s = 0; for (int i = 0; i < VTK; ++i) s += w[i]; CHECK(fabsf(s - 1) < 1e-6f && w[0] == w[1]);
    CHECK(v_half(0x3c00) == 1 && v_half(0xc000) == -2 && v_half(1) == 0x1p-24f && v_half(0x7c00) == INFINITY && v_half(0x3555) > .3332f && v_half(0x3555) < .3334f);
}
static void pager(void) {
    VPager p; int miss, fd = open("data", O_RDWR | O_CREAT | O_TRUNC, 0600); static uint8_t d[1 << 16], b[1 << 16]; for (int i = 0; i < 1 << 16; ++i) d[i] = (uint8_t)(i * 7 + (i >> 8)); CHECK(fd >= 0 && write(fd, d, sizeof d) == (ssize_t)sizeof d);
    CHECK(!v_pager_open(&p, 10, 3, 10, 0)); for (int i = 0; i < 3000; ++i) v_read(&p, fd, (uint64_t)(i % 64) * 1024, b + (i % 64) * 1024, 1024, -1); /* more than the ring holds */
    v_drain(&p); CHECK(!p.err[0] && !p.inflight && p.bytes == 3000 * 1024 && !memcmp(b, d, sizeof d));
    p.epoch = 1; int a = v_lookup(&p, 4, &miss); CHECK(miss && a >= 0); int c = v_lookup(&p, 5, &miss); CHECK(miss && c != a); CHECK(v_lookup(&p, 4, &miss) == a && !miss); int e = v_lookup(&p, 6, &miss); CHECK(miss && v_lookup(&p, 7, &miss) == -1);
    p.epoch = 2; CHECK(v_lookup(&p, 7, &miss) == c && miss && v_lookup(&p, 4, &miss) == a && !miss && p.slot_of[5] == -1); p.epoch = 3; p.busy[e] = 1; CHECK(v_lookup(&p, 9, &miss) == c); p.busy[e] = 0; /* oldest slot first, never one that is being read */
    v_read(&p, fd, (1 << 16) - 512, b, 1024, a); v_drain(&p); CHECK(strstr(p.err, "512 of 1024") && !p.inflight && !p.busy[a]); v_pager_close(&p); close(fd);
    CHECK(!v_pager_open(&p, 10, 2, 8, 1)); p.epoch = 1; CHECK(v_lookup(&p, 8, &miss) == 2 && miss && v_lookup(&p, 9, &miss) == -1); a = v_lookup(&p, 0, &miss); c = v_lookup(&p, 1, &miss); CHECK(a + c == 1 && v_lookup(&p, 2, &miss) == -1); /* two lists */
    p.epoch = 2; CHECK(v_lookup(&p, 9, &miss) == 2 && p.slot_of[8] == -1 && v_lookup(&p, 1, &miss) == c && !miss && v_lookup(&p, 7, &miss) == a && p.slot_of[0] == -1); v_pager_close(&p);
    volatile int none = -2; CHECK(v_pager_open(&p, 10, none, 10, 0) && p.map && strstr(p.err, "memory")); v_drain(&p); v_pager_close(&p); /* opened in part */
    r = v_new(); CHECK(v_pager_open(&r->io, 10, none, 10, 0)); v_io(r); CHECK(strstr(r->err, "flash") && !linfer_vulkan_close(r)); r = NULL;
}
static int pipes[2], ring;
static void *finish_read(void *p) { U p; usleep(300000); CHECK(write(pipes[1], "abcd", 4) == 4); return NULL; }
static void stuck_reads(void) { /* a pipe stands for flash that does not answer, a closed descriptor for a kernel that refuses calls */
    VPager p; static uint8_t b[8]; pthread_t t; CHECK(!pipe(pipes) && !v_pager_open(&p, 10, 3, 10, 0)); v_read(&p, pipes[0], 0, b, 4, 0); v_enter(&p, 0); v_read(&p, pipes[0], 0, b + 4, 4, 1); ring = p.fd; p.fd = 1 << 20;
    CHECK(!pthread_create(&t, NULL, finish_read, NULL)); v_drain(&p); CHECK(!pthread_join(t, NULL) && strstr(p.err, "io_uring") && !p.inflight && !p.stuck && !memcmp(b, "abcd", 4)); p.fd = ring; v_pager_close(&p); /* late, but in time */
    { int never[2], want[2] = { 0, 2 }; memset(b, 0, sizeof b); CHECK(!pipe(never) && !v_pager_open(&p, 10, 3, 10, 0)); v_read(&p, pipes[0], 0, b, 4, 0); v_read(&p, never[0], 0, b + 4, 4, 1); CHECK(p.loading == 2 && !pthread_create(&t, NULL, finish_read, NULL)); /* a layer waits for its own experts, not for a guess */
        v_filled(&p, want, 2); CHECK(!memcmp(b, "abcd", 4) && !p.busy[0] && p.busy[1] == 1 && p.loading == 1 && p.inflight == 1 && !pthread_join(t, NULL)); CHECK(write(never[1], "ab", 2) == 2); want[0] = 1; v_filled(&p, want, 1); CHECK(strstr(p.err, "2 of 4") && !p.inflight && !p.loading); v_pager_close(&p); close(never[0]); close(never[1]); }
    r = v_new(); CHECK(!v_pager_open(&r->io, 10, 3, 10, 0) && !posix_memalign((void **)&r->pages, 4096, 4096)); void *pages = r->pages; v_read(&r->io, pipes[0], 0, pages, 4, -1); v_enter(&r->io, 0); ring = r->io.fd; r->io.fd = 1 << 20;
    pthread_mutex_lock(&r->mu); v_fail(r, "stop"); CHECK(v_leave(r) == EIO && r->io.inflight == 1 && r->io.stuck && r->lost && r->io.map && r->pages == pages); /* the kernel may still write: everything stays */
    double t0 = v_ms(); CHECK(linfer_vulkan_accept(r, 1) == EIO && v_ms() - t0 < 1000); r->io.fd = ring; finish_read(NULL); usleep(100000); CHECK(!memcmp(pages, "abcd", 4) && linfer_vulkan_close(r) == EIO); r = NULL; /* later calls do not wait again */
    /* Live ring stalled read + guard stop + ahead=1: v_filled unblocks on stop, v_drain bounds at VDRAIN_MS, go stays unset. */
    { int want = 0; r = v_new(); CHECK(!v_pager_open(&r->io, 10, 3, 10, 0) && !posix_memalign((void **)&r->pages, 4096, 4096)); r->io.stop = &r->stop; pages = r->pages;
        r->dv = (VkDevice)64; r->ahead = r->held = 1; is_set = 0; r->stop = "memory pressure"; v_read(&r->io, pipes[0], 0, pages, 4, 0);
        t0 = v_ms(); v_filled(&r->io, &want, 1); pthread_mutex_lock(&r->mu); v_check_stop(r);
        CHECK(v_leave(r) == EIO && v_ms() - t0 < VDRAIN_MS + 1500 && r->io.inflight == 1 && !r->io.dead && r->io.stuck && r->lost && !is_set);
        finish_read(NULL); usleep(100000); r->dv = NULL; CHECK(!memcmp(pages, "abcd", 4) && linfer_vulkan_close(r) == EIO); r = NULL; }
    close(pipes[0]); close(pipes[1]);
}
static char said[176]; static int answered;
static void *ask(void *p) { linfer_vulkan_why(p, said, sizeof said); __atomic_store_n(&answered, 1, __ATOMIC_RELEASE); return NULL; }
static void reasons(void) { /* the reason is copied under the lock that the guard holds while it writes it */
    pthread_t t; r = v_new(); linfer_vulkan_why(r, said, sizeof said); CHECK(!strcmp(said, "invalid argument")); r->bad = "refused"; linfer_vulkan_why(r, said, sizeof said); CHECK(!strcmp(said, "refused"));
    pthread_mutex_lock(&r->mu); CHECK(!pthread_create(&t, NULL, ask, r)); usleep(100000); CHECK(!__atomic_load_n(&answered, __ATOMIC_ACQUIRE)); v_fail(r, "the guard's reason"); pthread_mutex_unlock(&r->mu);
    CHECK(!pthread_join(t, NULL) && !strcmp(said, "the guard's reason") && !linfer_vulkan_close(r)); r = NULL;
}
static void loader(void) { /* repacked bytes and an unaligned vector, against the definition */
    enum { N = 8448 }; static uint8_t f[4096 * 6], w[1 << 16]; rnd = 3; for (size_t i = 0; i < sizeof f; ++i) { rnd = rnd * 1664525 + 1013904223; f[i] = (uint8_t)(rnd >> 24); }
    int fd = open("data", O_RDWR | O_CREAT | O_TRUNC, 0600); CHECK(fd >= 0 && write(fd, f, sizeof f) == (ssize_t)sizeof f); r = v_new(); r->mfd = fd; r->t = calloc(3, sizeof *r->t); r->nt = 3; r->W[0].p = w;
    r->t[0] = (VTensor){ .fmt = 3, .rows = 64, .cols = 128, .off = 4112, .bytes = N, .w = 0 }; r->t[1] = (VTensor){ .fmt = 6, .rows = 1, .cols = 100, .off = 16000, .bytes = 400, .w = 1024 }; r->t[2] = (VTensor){ .fmt = 1, .w = VNONE }; v_loader(r); CHECK(!r->load_failed && !memcmp(w + 16384, f + 16000, 400));
    for (int t = 0; t < 2; ++t) for (int row = 0; row < 64; ++row) for (int i = 0; i < 64; ++i) { const uint8_t *s = f + 4112 + 4224 * t + 64 * row; int v = 0, h = i / 32, b = i % 32 / 8, k = i % 8; for (int p = 0; p < 8; ++p) v |= (s[8 * p + i / 8] >> k & 1) << p; CHECK(w[4224 * t + 64 * row + 4 * (k + 8 * h) + b] == v); }
    static uint8_t o[4224], d[VST]; v_unplane(f + 4112, o); v_split(o, d); CHECK(!memcmp(d + 2048, f + 4112 + 4096, 128)); /* split tile: both halves in 4-bit order, bound of the dropped nibbles */
    for (int row = 0; row < 64; ++row) { double e = 0; for (int i = 0; i < 64; ++i) { const uint8_t *q = f + 4112 + 64 * row; int v = 0; for (int p = 0; p < 8; ++p) v |= (q[8 * p + i / 8] >> (i % 8) & 1) << p;
            const int n = 32 * row + i / 2, sh = 4 * (i & 1); CHECK((d[n] >> sh & 15) == v >> 4 && (d[2240 + n] >> sh & 15) == (v & 15)); e += ((v & 15) - 7.5) * ((v & 15) - 7.5); }
        const int u = d[2176 + row], n = (int)(4 * e); CHECK(u * u * 14400 >= n * 65025 && (u - 1) * (u - 1) * 14400 < n * 65025); }
    for (int x = 0; x < 256; ++x) { memset(o, x, 4096); v_split(o, d); const int n = 64 * (2 * (x & 15) - 15) * (2 * (x & 15) - 15), u = d[2176]; CHECK(u * u * 14400 >= n * 65025 && (u - 1) * (u - 1) * 14400 < n * 65025 && (u == 255) == (n == 14400)); } /* never below the norm, also at its maximum */
    { static uint8_t w8[VPIECES]; LinferVulkan g; memset(&g, 0, sizeof g); for (int c = 0; c < VPIECES; ++c) g.W[c].p = w8; VTensor h = { .cols = VH, .w = 0 }, q = { .cols = VHW, .w = 100 }; const uint64_t per = VPIECE / (32 * VST);
        CHECK(per == 488 && v_tile(&g, &h, 33) == w8 + 33 * VST && v_tile(&g, &h, per * 32 - 1) == w8 + (per * 32 - 1) * VST && v_tile(&g, &h, per * 32) == w8 && v_tile(&g, &h, 2 * per * 32 + 5) == w8 + 5 * VST && v_tile(&g, &q, 129) == w8 + 1600 + 129 * VST); }
    r->t[1].off = sizeof f - 64; r->next_tensor = 0; v_loader(r); CHECK(r->load_failed); CHECK(!linfer_vulkan_close(r)); r = NULL;
    /* Extra malformed b.*.mhc.down with cols < 64 under guess=1 never enters split loader or divides by zero. */
    r = v_new(); r->mfd = open("data", O_RDONLY); CHECK(r->mfd >= 0); r->guess = 1; r->t = calloc(1, sizeof *r->t); r->nt = 1; r->W[0].p = w;
    strcpy(r->t[0].name, "b.99.mhc.down"); r->t[0].fmt = 3; r->t[0].rows = 1; r->t[0].cols = 16; r->t[0].bytes = 4224;
    CHECK(!v_place(r) && !r->t[0].split); v_loader(r); CHECK(!r->load_failed && !linfer_vulkan_close(r)); r = NULL;
}
static void sessions(void) {
    int32_t p[150], next[VSTEP], d, c[9]; float q; for (int i = 0; i < 150; ++i) p[i] = 10 + i;
    fresh(0, 700); reply[0] = 500; CHECK(linfer_vulkan_verify(r, p, 1, next, NULL) == EINVAL && strstr(r->bad, "no prompt") && !submits);
    CHECK(!linfer_vulkan_prefill(r, p, 150, 1, next) && next[0] == 500 && r->len == 150 && r->npend == 0 && r->mtpos == 149);
    CHECK(scanned == 2 * VVOCAB); /* chunks of 32 and 22 tokens are recorded; both scan every row once */
    CHECK(submits == 5 * 41 + 5 && seen[0].pos == 0 && seen[42].pos == 32 && seen[4 * 42].pos == 128 && seen[4 * 42 + 41].pos == 128 && r->hist[149] == 159); /* chunks of 32, 32, 32, 32 and 22, each with the drafter's warm-up */
    reply[0] = 501; CHECK(!linfer_vulkan_draft(r, 500, &d, &q) && d == 501 && q == .75f && seen[nseen - 1].pos == 149); CHECK(!linfer_vulkan_draft(r, 501, &d, &q) && seen[nseen - 1].pos == 150);
    c[0] = 500; c[1] = 501; c[2] = 502; reply[1] = 600; reply[2] = 601; CHECK(!linfer_vulkan_verify(r, c, 3, next, NULL) && next[1] == 600 && next[2] == 601 && seen[nseen - 1].pos == 150 && !seen[nseen - 1].np);
    CHECK(linfer_vulkan_accept(r, 0) == EINVAL && linfer_vulkan_accept(r, 4) == EINVAL && !linfer_vulkan_accept(r, 2) && r->len == 152 && r->npend == 2 && linfer_vulkan_accept(r, 1) == EINVAL);
    CHECK(!linfer_vulkan_draft(r, 600, &d, &q) && seen[nseen - 1].pos == 150 && r->mtpos == 152 && !linfer_vulkan_draft(r, d, &d, &q) && seen[nseen - 1].pos == 152);
    c[0] = 600; CHECK(!linfer_vulkan_verify(r, c, 1, next, NULL) && seen[nseen - 1].pos == 152 && seen[nseen - 1].np == 2 && r->hist[152] == 600 && r->hist[151] == 501 && !linfer_vulkan_accept(r, 1)); /* the place of a rejected token is reused */
    int32_t t = 601; CHECK(!linfer_vulkan_verify(r, &t, 1, next, NULL)); uint64_t x2 = 601ull * r->mult[0] ^ 600ull * r->mult[1], x3 = x2 ^ 501ull * r->mult[2]; CHECK(r->erow[0][3] == x2 % r->vs[3] + r->vo[3] && r->erow[0][9] == x3 % r->vs[9] + r->vo[9] && !linfer_vulkan_accept(r, 1));
    int cmds = commands, flushes = 0, pos = r->len; nan_routes = 1; /* 16 pending updates force one flush; a program is recorded once; NaN logits still route */
    for (int i = 0; i < 60; ++i) { CHECK(!linfer_vulkan_verify(r, &t, 1, next, NULL)); Seen s = seen[nseen - 1]; CHECK(s.pos == pos + i && s.np <= VPEND && s.flush == (s.np == VPEND)); flushes += s.flush; CHECK(!linfer_vulkan_accept(r, 1)); for (int k = 0; k < VTK; ++k) { const uint32_t *o = r->hi + r->h_sel + 2 * k; CHECK(o[0] < VBANKS && ((uint64_t)o[1] + v_xsize(3) / 8) * 8 <= r->E[o[0]].n); } }
    CHECK(flushes >= 3 && commands == cmds); nan_routes = 0;
    int before = submits; /* refused requests submit nothing and the session goes on */
#define REFUSED(call, text) CHECK((call) == EINVAL && strstr(r->bad, text) && submits == before && !r->err[0])
    REFUSED(linfer_vulkan_draft(r, 1, &d, &q), "behind"); c[0] = VVOCAB; REFUSED(linfer_vulkan_verify(r, c, 1, next, NULL), "range"); c[0] = -1; REFUSED(linfer_vulkan_prefill(r, c, 1, 0, next), "range"); CHECK(r->len == pos + 60); memset(c, 0, sizeof c); REFUSED(linfer_vulkan_verify(r, c, 9, next, NULL), "more than 8"); REFUSED(linfer_vulkan_verify(r, c, 0, next, NULL), "2048");
    CHECK(!linfer_vulkan_verify(r, &t, 1, next, NULL)); before = submits; REFUSED(linfer_vulkan_verify(r, &t, 1, next, NULL), "open"); REFUSED(linfer_vulkan_draft(r, 1, &d, &q), "open"); CHECK(!linfer_vulkan_accept(r, 1)); static float l[VVOCAB * 2]; CHECK(!linfer_vulkan_verify(r, c, 2, next, l) && !linfer_vulkan_accept(r, 2));
    static int32_t big[VMAXPOS + 1]; before = submits; REFUSED(linfer_vulkan_prefill(r, big, VMAXPOS + 1, 0, next), "2048"); CHECK(!linfer_vulkan_prefill(r, big, VMAXPOS, 1, next)); before = submits; REFUSED(linfer_vulkan_verify(r, &t, 1, next, NULL), "2048"); REFUSED(linfer_vulkan_draft(r, 1, &d, &q), "2048"); CHECK(!linfer_vulkan_prefill(r, p, 5, 1, next) && r->npend == 5);
    for (int M = 9; M < 32; ++M) CHECK(!linfer_vulkan_prefill(r, p, 32 + M, 1, next) && !linfer_vulkan_draft(r, 1, &d, &q)); /* odd chunk sizes and drafts from any row are recorded, used and freed */
    CHECK(r->nprog <= VPROGS && !r->tmp.n && commands < 41 * VPROGS);
    put_file("feed", "3 40\n"); r->guarded = 1; r->feed = "feed"; before = submits; REFUSED(linfer_vulkan_verify(r, &t, 1, next, NULL), "status 3"); REFUSED(linfer_vulkan_draft(r, 1, &d, &q), "status 3"); put_file("feed", "1 38\n"); CHECK(!linfer_vulkan_verify(r, &t, 1, next, NULL) && !linfer_vulkan_accept(r, 1));
    hot_at = submits + 50; CHECK(linfer_vulkan_prefill(r, p, 150, 1, next) == EINVAL && strstr(r->bad, "status 3") && submits < hot_at + 41 && !r->err[0]); before = submits; put_file("feed", "0 30\n"); /* hot midway: the prompt is dropped */
    REFUSED(linfer_vulkan_draft(r, 1, &d, &q), "behind"); REFUSED(linfer_vulkan_verify(r, &t, 1, next, NULL), "no prompt"); r->guarded = hot_at = 0; CHECK(!linfer_vulkan_prefill(r, p, 5, 0, next));
    fail_submit = 7; CHECK(linfer_vulkan_verify(r, &t, 1, next, NULL) == EIO && strstr(r->err, "Vulkan error -2") && !live && !r->dv); CHECK(linfer_vulkan_prefill(r, p, 5, 0, next) == EIO && strstr(r->err, "-2")); /* a driver error ends the session and gives everything back */
    fresh(1, 700); CHECK(!linfer_vulkan_prefill(r, p, 40, 1, next) && !linfer_vulkan_verify(r, &t, 1, next, NULL)); r->stop = "memory pressure"; CHECK(linfer_vulkan_accept(r, 1) == EIO && strstr(r->err, "given back") && !live); /* the guard's mark */
    fresh(1, VMIN_MIB); CHECK(!linfer_vulkan_prefill(r, p, 3, 0, next)); proc(0, 0, 0, 4000); CHECK(!v_guard_open(&r->guard, "proc") && !pthread_create(&r->watcher, NULL, v_watch, r)); r->watching = 1; usleep(500000); CHECK(live); proc(0, 0, 0, 900); /* idle: the guard frees the memory itself */
    for (int i = 0; i < 50; ++i) { usleep(100000); pthread_mutex_lock(&r->mu); int gone = !r->dv; pthread_mutex_unlock(&r->mu); if (gone) break; } CHECK(linfer_vulkan_verify(r, &t, 1, next, NULL) == EIO && strstr(r->err, "1850") && !live);
    fresh(1, VMIN_MIB); CHECK(!linfer_vulkan_prefill(r, p, 3, 0, next)); proc(0, 0, 0, 4000); CHECK(!v_guard_open(&r->guard, "proc")); pthread_mutex_lock(&r->mu); CHECK(!pthread_create(&r->watcher, NULL, v_watch, r)); r->watching = 1; proc(0, 0, 0, 900); /* the stop comes after a call's last submission */
    for (int i = 0; i < 50 && !__atomic_load_n(&r->stop, __ATOMIC_ACQUIRE); ++i) usleep(100000);
    CHECK(r->stop); usleep(300000); CHECK(live && !r->err[0] && !v_leave(r));
    int gone = 0; for (int i = 0; i < 50 && !gone; ++i) { usleep(100000); pthread_mutex_lock(&r->mu); gone = !r->dv; pthread_mutex_unlock(&r->mu); } CHECK(gone && !live && strstr(r->err, "1850")); /* no further call is needed */
    file = "mixed"; experts[0] = experts[1] = 0; fresh(1, 700); CHECK(r->io.extra == VDRAFTX && r->io.nslot == (int)(((700ull << 20) - VDRAFTX * v_xsize(3)) / v_xsize(2)) && r->l[3].m.up.bits == 4 && r->fin.up.bits == 4 && r->mix.up.bits == 8 && r->l[VLAYERS].a.up.bits == 8);
    CHECK(!linfer_vulkan_prefill(r, p, 40, 1, next) && experts[0] == 2 * 2 * 40 && !experts[1]); /* two chunk sizes, 40 layers, two products */
    for (int i = 0; i < 40; ++i) { CHECK(!linfer_vulkan_draft(r, 500, &d, &q) && !linfer_vulkan_draft(r, d, &d, &q)); uint32_t *o = r->hi + r->h_sel; for (int k = 0; k < VTK; ++k) CHECK(o[2 * k] == VBANKS - 1 && ((uint64_t)o[2 * k + 1] * 8 + v_xsize(3)) <= r->E[VBANKS - 1].n); /* the drafter's own slots */
        CHECK(!linfer_vulkan_verify(r, c, 3, next, NULL) && !linfer_vulkan_accept(r, 1)); for (int k = 0; k < 3 * VTK; ++k) CHECK(o[2 * k] < VBANKS - 1 && ((uint64_t)o[2 * k + 1] * 8 + v_xsize(2)) <= r->E[o[2 * k]].n); }
    CHECK(experts[1]); fresh(1, VMAX_MIB); CHECK(r->io.nslot == (VBANKS - 1) * 151);
    file = "hetero"; experts[0] = experts[1] = 0; fresh(1, 700); CHECK(r->xb_max == 3 && r->xb_mix == 1 && r->io.extra == VDRAFTX && r->io.nslot == (int)(((700ull << 20) - VDRAFTX * v_xsize(3)) / v_xsize(3)));
    CHECK(!linfer_vulkan_prefill(r, p, 40, 1, next) && experts[0] == 2 * 2 * 30 && experts[1] == 2 * 2 * 10); /* 30 HQ2_HAD + 10 HQ3_HAD backbone layers */
    for (int i = 0; i < 12; ++i) { CHECK(!linfer_vulkan_draft(r, 500, &d, &q) && !linfer_vulkan_draft(r, d, &d, &q)); uint32_t *o = r->hi + r->h_sel; for (int k = 0; k < VTK; ++k) CHECK(o[2 * k] == VBANKS - 1 && ((uint64_t)o[2 * k + 1] * 8 + v_xsize(3)) <= r->E[VBANKS - 1].n);
        CHECK(!linfer_vulkan_verify(r, c, 3, next, NULL) && !linfer_vulkan_accept(r, 1)); }
    CHECK(!linfer_vulkan_close(r) && !live); r = NULL; fresh(1, 700); CHECK(!linfer_vulkan_prefill(r, p, 8, 1, next) && !linfer_vulkan_close(r) && !live); r = NULL; /* idle unload & wake reopen return 100% of GPU memory */
    file = "model";
    ahead = 1; fresh(1, 700); CHECK(!linfer_vulkan_prefill(r, p, 40, 1, next)); before = submits; for (int i = 0; i < 3; ++i) CHECK(!linfer_vulkan_verify(r, &t, 1, next, NULL) && !linfer_vulkan_accept(r, 1) && !r->held && !is_set); CHECK(submits == before + 3 * 41); /* queue-ahead: every waiting layer is released */
    for (int at = 1; at <= 41; at += 8) { fail_submit = at; CHECK(linfer_vulkan_verify(r, &t, 1, next, NULL) == EIO && strstr(r->err, "-2") && !live && !waiting); fresh(1, 700); CHECK(!linfer_vulkan_prefill(r, p, 3, 0, next)); } /* also when a step breaks off */
    { int n = live; fail_submit = 5; fail_set_event = 1; CHECK(linfer_vulkan_verify(r, &t, 1, next, NULL) == EIO && r->lost && live == n); fail_set_event = 0; r->lost = 0; v_release(r); CHECK(!live && !waiting); CHECK(!linfer_vulkan_close(r)); r = NULL; } /* failed vkSetEvent skips WaitIdle */
    ahead = 0;
    for (int i = 0; i < 4; ++i) { ahead = i & 1; guess = 1; file = i & 2 ? "mixed" : "model"; fresh(1, 700); CHECK(!linfer_vulkan_prefill(r, p, 40, 1, next) && !r->io.guesses && v_find(r, "b.1.mhc.down", "")->split && !v_find(r, "b.0.mhc.down", "")->split); /* prefetch: verify steps only */
        for (int k = 0; k < 40; ++k) { nan_routes = k & 1; CHECK(!linfer_vulkan_draft(r, 500, &d, &q) && !linfer_vulkan_verify(r, c, 1 + k % 8, next, NULL) && !linfer_vulkan_accept(r, 1)); } nan_routes = 0; CHECK(r->io.guesses > 20 && r->io.guesses < r->io.misses);
        r->io.epoch += 2; v_drain(&r->io); for (int j = 0; j < 2 * VSTEP * VNE; ++j) r->hf[r->h_gl + j] = (float)(j % VNE); int miss, s = r->io.slot_of[5 * VNE + 250]; if (s < 0) s = v_lookup(&r->io, 5 * VNE + 250, &miss); /* the order of the wanted experts */
        for (int j = 0; j < VTK; ++j) for (int m = 0; m < 2; ++m) { const int key = (5 + m) * VNE + 255 - j; if (key != 5 * VNE + 250 && r->io.slot_of[key] >= 0) { r->io.key_of[r->io.slot_of[key]] = -1; r->io.slot_of[key] = -1; } }
        v_guesses(r, 5, 2); CHECK(r->nwant == 2 * 7 + 2 * VNEXT && r->want[0] == 5 * VNE + 255 && r->want[1] == r->want[0] && r->want[13] == 5 * VNE + 248 && r->want[14] == 6 * VNE + 255 && r->want[25] == 6 * VNE + 250); CHECK(r->io.next[r->io.nslot + r->io.extra] == s);
        r->io.loading = 2; v_prefetch(r); CHECK(!r->iwant); r->io.loading = 1; v_prefetch(r); CHECK(r->iwant && r->io.slot_of[5 * VNE + 255] >= 0); v_drain(&r->io); r->io.loading = 0; while (r->iwant < r->nwant) v_prefetch(r); v_drain(&r->io); CHECK(!r->io.loading && !r->io.err[0]); v_guesses(r, VLAYERS - 1, 1); CHECK(r->nwant <= VTK);
        fail_submit = 9; CHECK(linfer_vulkan_verify(r, c, 3, next, NULL) == EIO && strstr(r->err, "-2") && !live && !waiting); }
    ahead = guess = 0; file = "model";
    fresh(0, VMIN_MIB); CHECK(!linfer_vulkan_prefill(r, p, 3, 0, next)); int n = live; lost_event = 1; CHECK(linfer_vulkan_verify(r, &t, 1, next, NULL) == EIO && strstr(r->err, "60 s") && r->lost && live == n); /* a lost device keeps its memory: the GPU may still use it */
    r->lost = 0; v_release(r); CHECK(!live); CHECK(!linfer_vulkan_close(r)); r = NULL;
}
static void refusals(void) { /* open: files, shapes, driver, options */
    float *rope = calloc((VMAXPOS + 64) * 64, 4); CHECK(rope);
#define OPEN_FAILS(text, ...) do { CHECK(linfer_vulkan_open(&r, __VA_ARGS__, 0) == EIO && strstr(r->err, text)); CHECK(!linfer_vulkan_close(r)); r = NULL; } while (0)
    OPEN_FAILS("model:", "absent", "engram", rope, 1024, "x", "off", 0); OPEN_FAILS("Engram", "model", "absent", rope, 1024, "x", "off", 0); OPEN_FAILS("384", "model", "engram", rope, 100, "x", "off", 0); OPEN_FAILS("384", "model", "engram", rope, 4096, "x", "off", 0);
    OPEN_FAILS("no guard", "model", "engram", rope, 1024, "x", NULL, 0); OPEN_FAILS("missing", "model", "engram", rope, 1024, "x", "no-feed", 0); OPEN_FAILS("Vulkan library", "model", "engram", rope, 1024, "./absent.so", "off", 0); OPEN_FAILS("not a Vulkan library", "model", "engram", rope, 1024, "libm.so.6", "off", 0); OPEN_FAILS("too short", "model", "table", rope, 1024, "x", "off", 0);
    static const char *names[] = { "tok_embd", "lm_head", "hc_mix.down", "b.0.ahc.up", "b.7.mhc.inj", "b.3.sa.q", "b.4.dn.qkv", "b.39.moe.exp_gu", "b.12.moe.exp_dn", "mtp.l.moe.gate", "mtp.fc_hid", "b.1.ple.v_proj" };
    for (size_t i = 0; i < sizeof names / sizeof *names; ++i) { model("bad", names[i]); r = v_new(); CHECK(v_open_files(r, "bad", "engram", 0) && strstr(r->err, names[i])); CHECK(!linfer_vulkan_close(r)); r = NULL; }
    mixed = 1; model("bad", "b.3.mhc.up"); r = v_new(); CHECK(v_open_files(r, "bad", "engram", 0) && strstr(r->err, "b.3.mhc.up")); CHECK(!linfer_vulkan_close(r)); mixed = 0; /* exp_gu and exp_dn within a layer must share one width */
    r = v_new(); CHECK(!v_open_files(r, "mixed", "engram", 0)); VTensor *t = v_find(r, "b.5.moe.exp_gu", ""), *t2 = v_find(r, "b.5.moe.exp_dn", ""); t->fmt = 1; r->sused = r->hused = 0; CHECK(v_layers(r) && strstr(r->err, "b.5.moe.exp_dn")); r->err[0] = 0; t2->fmt = 1; r->sused = r->hused = 0; CHECK(!v_layers(r) && r->xb_max == 3 && r->xb_mix == 1); CHECK(!linfer_vulkan_close(r));
    for (int had = 0; had <= 128; had += 32) { r = v_new(); CHECK(!v_open_files(r, "model", "engram", 0)); v_find(r, "tok_embd", "")->had = had; r->sused = r->hused = 0; const int bad = v_layers(r) != 0; CHECK(bad == (had % 64 || had > 64) && (!bad || strstr(r->err, "tok_embd"))); CHECK(!linfer_vulkan_close(r)); }
    r = v_new(); hidden = "vkCmdDispatch"; CHECK(v_device(r, entry) && strstr(r->err, "vkCmdDispatch")); hidden = NULL; CHECK(!linfer_vulkan_close(r) && !live); r = v_new(); r->ahead = foreign = 1; CHECK(v_device(r, entry) && strstr(r->err, "only on Mesa")); foreign = 0; CHECK(!linfer_vulkan_close(r) && !live);
#define DEVICE(text, spars) do { r = v_new(); if (*text) CHECK(v_device(r, entry) && strstr(r->err, text)); else CHECK(!v_device(r, entry) && r->sparse == spars); CHECK(!linfer_vulkan_close(r) && !live); } while (0)
    family = VK_QUEUE_GRAPHICS_BIT; DEVICE("no compute queue", 0); family = 7 | VK_QUEUE_SPARSE_BINDING_BIT; group_x = 256; DEVICE("too low", 0); group_x = 1024; group_y = 16; DEVICE("too low", 0); group_y = 1024;
    sparse = 1; DEVICE("", 1); placed = 1 << 21; DEVICE("", 0); placed = 4096; family = 7; DEVICE("", 0); family = 7 | VK_QUEUE_SPARSE_BINDING_BIT; sparse = 1; /* no placed 2 MiB memories where the driver cannot */
    r = v_new(); CHECK(!v_device(r, entry)); r->nmaps = (int)(sizeof r->maps / sizeof *r->maps); CHECK(!v_buffer(r, 1 << 21, 0).p && strstr(r->err, "address space")); r->nmaps = 0; CHECK(!linfer_vulkan_close(r) && !live);
    sparse = 0; r = NULL; free(rope);
}
int main(void) {
    CHECK(!table(0)); for (int i = 1; i <= 12; ++i) CHECK(table(i));
    guards(); routes(); pager(); stuck_reads(); reasons(); loader(); model("model", NULL); mixed = 1; model("mixed", NULL); mixed = 0; hetero = 1; model("hetero", NULL); hetero = 0; LinferVulkan h; memset(&h, 0, sizeof h); uint64_t rows = v_hash_tables(&h); int fd = open("engram", O_RDWR | O_CREAT | O_TRUNC, 0600); CHECK(fd >= 0 && !ftruncate(fd, (off_t)((rows + 59) / 60 * 4096))); close(fd);
    refusals(); sessions(); printf("vulkan resident host: ok, %d dispatches checked\n", dispatches); return 0;
}
