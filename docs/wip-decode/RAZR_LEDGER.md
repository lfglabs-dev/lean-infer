# Razr lever ledger (started 2026-12-22)
Measurements unless marked "calc" (computed) or "sim" (replay of captured routes). Phone: Razr 60 Ultra, SM8750, Adreno 830.

## Memory limits (summary)
Expert caches of 1024 and 1536 MiB in the Vulkan prototype have each triggered low-memory kills of cached background apps (4 in total) with 2.3-2.8 GB MemAvailable. The engine now exits when the "full" memory-stall counter passes 150 ms per second; 3 runs at 1024 MiB since then, 0 kills, thin margin.

## Baseline, main 4b8ca9e (phone's own pack), tg128, W=1
--cdsp, preload 3072, expert cache 1024, LINFER_IO_URING=1, LINFER_CDSP_M_THRESHOLD=128. **n=3, not 5** (stopped for heat): decode 3.0, 2.3, 2.2 tok/s, median 2.3; prefill 8.7, 8.5, 8.9. 0 kills. Same text in all runs.
Runs 2 and 3 are slower for two visible reasons: CPU clocks fell to 1.4-2.0 GHz, and RSS fell from 1385 to 385 MB while bytes read per run rose from 39 to 62 GB. That fits trimExpertCaches releasing the caches between requests below 2568 MiB available, with nothing in the code re-enabling them.

## What the hardware gives
| quantity | value |
|---|---|
| CPU read, 1 / 2 / 8 threads | 61.5 / 67.7 / 66.9 GB/s |
| GPU plain read shader, best of 3 shapes | 42.8 GB/s; the HQ4 projection reaches 62-66 GB/s, so the plain shader is not the limit |
| CPU + GPU together | 65 GB/s total: they share one limit, so splitting dense work between them adds nothing |
| Flash, O_DIRECT, 1248 KiB random | 2.3-2.4 GB/s from queue depth 2; 0.65 at depth 1; smaller reads are slower |
| Vulkan outside the container | works: rootfs Mesa 26.3.1 Turnip/KGSL, loaded directly without a loader |
| HQ4 8192x2048 | 0.146 ms GPU, 0.250 ms wall with submit and fence; 0.135 ms each in a 60-dispatch buffer |
| small dispatch with barrier / recording | 2.1 us / 0.6 us |
| imported memory | dma-buf works at full speed (0.139 ms); VK_EXT_external_memory_host is absent; O_DIRECT into Vulkan memory works, so no copy |
Calc: about 1.6 GiB dense per token at 62 GB/s is about 28 ms; 390 MiB of experts, all from flash, is about 170 ms. Flash misses are the wall, then RAM bandwidth.
The 149 ms of routed experts in the old engine is not split into wait, copy and compute yet.

## Expert routes
- sim, LRU over all layers, BF16 routes, W=1: hit 0.67 at 1.0 GB, 0.80 at 2.0 GB, 0.89 at 3.1 GB. Decayed LFU is within 0.01 from 2 GB up. A static hot set is much worse (0.52 at 2.0 GB).
- sim, LRU, coordinator's HQ3 trace (spark/routes.bin, tools/sim3.py; first window is warm-up). HQ3 and BF16 routes agree on 88.5% of experts; overlap with the previous token 3.78 of 8.

| W | distinct per layer | 1024 MiB | 1536 | 2048 | 2560 | 3072 |
|---|---|---|---|---|---|---|
| 1 | 8.0 | 0.657, 134 MiB/step | 0.743, 100 | 0.802, 77 | 0.848, 59 | 0.883, 45 |
| 2 | 12.2 | 0.549, 268 | 0.662, 201 | 0.740, 154 | 0.800, 119 | 0.847, 91 |
| 3 | 15.7 | 0.464, 411 | 0.605, 303 | 0.698, 232 | 0.768, 178 | 0.822, 137 |
| 4 | 18.8 | 0.430, 522 | 0.564, 400 | 0.663, 309 | 0.741, 238 | 0.801, 183 |

  Batching loads each distinct expert once, but with a cache it does not reduce flash per delivered token: at 2048 MiB and the Spark's 1.92 tokens per step, W=3 reads about 121 MiB per token (calc) against 77 for W=1. MTP pays here only if the shared dense pass saves more than the extra reads cost.
- **Refuted (sim): prefetch from a route predictor.** Next layer's hyper block and router applied to the previous layer's output finds 78% of the true top 8 (93% within its top 16). In an event model it cuts demand misses from 65 to 23 per token at 2.0 GB but raises reads from 80 to 117 MiB, and total time does not improve (78.1 against 81.0 ms). Flash is limited by bandwidth, not latency.

## Vulkan engine prototype (razr/vk, not integrated in lean-infer)
Whole layers per command buffer, one submit per layer, router logits read by the CPU, misses read straight into a GPU-visible LRU cache, deferred recurrent updates, MTP path written but not run yet. It uses the calibrated HQ3 pack (copied to linfer-razr/m), which differs from the phone's pack, so text is not comparable with the baseline.
| what | result |
|---|---|
| first run, tg8, n=1, 1024 MiB cache | 5.04 tok/s, 198.5 ms/step: GPU 116.8, flash stall 74.0; hit 0.63, 144.6 MiB read per step; prefill 11.7 tok/s |
| GPU time with every expert cached, one barrier per dispatch | 48.0 ms per token, 1216 dispatches: lm_head 7.9, experts 7.6, qkv and sa.q 6.0, hyper down 3.6, inj 3.3, up 3.0 |
| loss, window 0 of 8 (255 tokens) | PPL 4.1528, CPU trace 4.2108. One window only; the frozen gate needs all 8 |
GPU time per step is 117 ms in decode against 48 ms with cached experts. Lower GPU clocks during flash waits are a guess, not measured.
| tried after that | result |
|---|---|
| skip padded rows in the dense kernel | in the loss run above; speed not measured yet |

## Next
tg128 with the prototype, W=1 to 3; find why GPU time doubles in decode; lower the load-time memory stall; all 8 loss windows in cooled pieces.
