# Lever ledger (started 2026-12-22)
All numbers are measurements unless marked "calc". Spark = GB10, HQ3 pack, greedy, delivered tokens.

## Baselines
| device | engine | prefill tok/s | decode tok/s | notes |
|---|---|---|---|---|
| Spark | llama.cpp CUDA IQ2_XXS | 1371 (pp128 median) | 60.3 (tg64 median, 5 runs 60.0-74.1) | tg128 pending |
| Spark | lean-infer main 4b8ca9e LINFER_CUDA_MIB=18000 | 14.0 | 3.2 (3 runs) | per-projection offload |
| Razr | lean-infer main 4b8ca9e, --cdsp, preload 3072, expert cache 1024 MiB, LINFER_IO_URING=1, LINFER_CDSP_M_THRESHOLD=128 | 9.1 | 2.8 | ONE run of 16 tokens, profiler on, 0 lmkd kills; CPU capped at 2.4 GHz by the system; thermal status 0 before, 2 after. Not yet the tg128 x5 baseline |
| Razr | same without the two variables | 1.8 | 2.7 | one run of 16 tokens |

PPL, frozen 8x512 (2040 scored): **BF16 reference 7.5204** (so <5.25 is not reachable by quantization on this protocol); HQ3 CPU/CUDA trace 7.7317; HQ2 9.0867; llama.cpp IQ2_XXS 7.3428.

## Format facts (.linfer record fmt = 0 HQ2, 1 HQ3, 2 HQ4, 3 HQ8)
HQ3 pack really is: experts HQ3 had64; dense qkv/z/out/q/k/v/o/shared and PLE HQ4 had64; tok_embd HQ4; hyper down/up/inj, dn.a/b, gate, sh_w, iqk, lm_head **HQ8**.
Bytes/token W=1 (calc from the tensor table): ~2.0 GiB, of which lm_head 500 MiB, hyper 330 MiB, experts 390 MiB. Read bandwidth 224-234 GB/s.

## Razr decode budget (op profile, W1, 15 decode steps, inclusive, ms/token)
total ~356 = routed experts 149.2, DeltaNet 66.7 (recurrence 15.0), hyper-connections 66.5 (down 32.9, up 15.8), QSA 21.4, lm_head 21.6, MoE other 24.3 (gate 8.6, shared 14.6), PLE 3.8, rest ~2.
Safety: preload 4096 + cache 2048 MiB made lmkd kill 7 cached apps; do not use that size. razr/bench.py now stops the server at the first kill.

## Spark levers
| # | lever | result |
|---|---|---|
| S1 | GPU-resident prototype (spark/engine.cu, kern.h) | PPL 7.7140 on the frozen protocol (trace 7.7317); tg128 29.0-42.4, median 35.5 tok/s; pp128 354-503; 945 launches/token. MAXPOS 2048, no QSA index selection past its budget, no MTP. |
| S2 | HQ8 planes repacked to bytes at load (lossless), hyper blocks fused into 2 kernels | launches 945 -> 702; tg128 median 35.5 -> 44.5 (noisy: another job on the GPU); window-1 metrics identical |
| S3 | 16-byte weight loads | no gain on lm_head (113 GB/s before and after); kept, harmless |
| S4 | token count fixed at compile time in k_gemm | lm_head unchanged; qkv SEG1 min 39.0 -> 15.1 us (L2-resident microbench); busy 17.8 ms/token |
| S5 | interleave rows inside each tile (warp-contiguous 16-byte chunks), at load, lossless | lm_head 4.39 -> 2.34 ms (~224 GB/s; a plain read takes 2.14-2.4); busy 17.8 -> 15.65 ms/token; tg128 runs 60.0 56.7 41.7 32.2 63.6, median 56.7, GPU shared with another job; window-1 metrics identical |
| S6 | GPU MTP (blk.40), batched verify, deferred rank-1 recurrent updates (no state copy on rejection) | tg128 medians, 5 runs, GPU 2437 MHz, 65 C, another job present in the last run: W1 64.4 (50.1-65.5), W2 80.6, W3 82.8 (61.0-83.4), W4 74.0, W5 66.2; accepted W2 51/78, W3 67/123, W4 71/171, W5 75/211; output identical to W1 at every width |
| S7 | explicit fmaf in row_sum and the recurrence | fixes a W-dependent rounding difference (compiler contraction); `consist` test: 0/24 tokens differ for groups 1,2,3,4,8 and rejected drafts; PPL 7.7140 unchanged |
| S8 | per-call host staging slots guarded by events | fixes a race: one W1 run had produced a different output because a pinned buffer was rewritten before its async copy finished |
| S9 | 4-bit draft head (high nibble of HQ8), verification still HQ8 | quiet-GPU runs, interleaved: W3 85.0 vs 81.3, W4 81.8 vs 72.7 tok/s (n=1 each); accepted W3 64/129 vs 67/123, W4 70/174 vs 71/171; text identical. Kept. Analysis on 24 real hidden states: coarse top-1 correct 24/24 (4 bit), 22/24 (3 bit), 18/24 (2 bit) |
| S10 | fuse swiglu+rotate+quantize into the expert down kernel, shared expert into the expert grid | no gain: quiet W1 63.5 vs 63.6, W3 84.3 vs 85.8. Reverted |
| S11 | CUDA graphs per batch shape; position and pending count moved to device memory | microbench: 2.52 -> 0.93 us per dependent launch. Quiet, interleaved: W1 62.9 (n=2) -> 69.9 (n=1), W3 85.1 (n=2) -> 91.1 (n=2) tok/s; all-run medians 57.1 -> 64.0 and 70.3 -> 85.8 (n=9). consist 0/24 differ. Kept |
| S12 | leave rank-1 DeltaNet updates pending, write the 2 MB states every 16 tokens | k_deltanet 53 -> 26 us without a flush. Quiet, interleaved: W1 70.3 (n=2) -> 74.2 (n=3), W3 90.4 (n=2) -> 95.9 (n=1); all-run medians 59.9 -> 67.1, 76.4 -> 84.2 (n=9). consist 0/24 differ. 32 is no better than 16. Kept |
| S13 | expert kernel segments (gu 8 / dn 2, 4/4, 8/4 instead of 4/2) | 6 prompts, tg64, quiet: W1 13.25-13.42 vs 13.56 ms/step, W3 20.39-20.80 vs 20.64; n=1-2, inside noise. Not changed. An apparent 103.6 vs 95.3 tok/s on one prompt was different text with luckier drafts |
| S14 | draft only from the first 65,536 token ids (verification keeps all 248,320) | six prompts, tg64, quiet n=1-2: W3 21.04 -> 18.85 ms/step at 1.93 -> 1.92 tok/step (91.7 -> 101.9 tok/s); W4 24.16 -> 20.66 ms/step (85.5 -> 99.9). 32,768 ids: 18.69 and 20.52. Kept 65,536. Risk: other scripts use higher ids, so acceptance there may fall; text cannot change |
| S15 | adaptive drafting, stop when the chain's draft probability falls below 0.5 | kept, see V1 |
| V1 | sustained tg128 validation, six prompts x 5 runs, 2431 MHz, 70 C | quiet medians: W1 75.2 (n=4), W3 98.2 (n=3), adaptive 106.6 (n=3); all 30 runs with another job present: 63.3, 91.2, 97.5. Adaptive 2.03 tok/step, 393/806 drafts accepted. Text equals W1 in all runs. Step costs p10: verify w=1..8 12.7 14.2 16.2 16.8 18.6 20.7 22.5 24.4 ms, draft 0.84 ms |
| S16 | 4-bit truncation of HQ8 matrices (quality probe, 8 windows) | PPL lm_head 7.957, hyper down 7.885, hyper up 9.665, down+up 9.508; gate is 7.7317. Rejected. (Truncation only: no recalibration from BF16 was tried) |
| S17 | prefetch the next matrix or routed experts into L2 (~20 MiB, 1.1 TB/s on reread) on a parallel graph branch during latency-bound kernels | verify w=1 median 12.45 ms without; 13.27 (dn.out/sa.o), 12.56 (qkv+z), 12.48 (experts), 12.60 (shared+gate), 13.42 (all). w=3 18.92 without, 19.15-20.13 with. 80 interleaved repetitions, logits bit-identical. Refuted, reverted |

Benchmark rule since S13: six prompts (first 128 tokens of six 512-token WikiText windows), ms/step and tok/step reported separately, each variant's text compared with its own W1 text. Earlier W3 numbers are one prompt and read high: six prompts give 1.93 tok/step, about 93.5 tok/s at that revision.

Method: another job starts on the GPU about every 20 s. bench.py polls the process list and reports medians over runs with no other compute process ("quiet") and over all runs. Quiet counts are still small; final numbers need n >= 5.

Corrected: the earlier claim that the 5-bit bound leaves at most 1,212 rows came from 24 states of one window. Over all 4,088 positions it is mean 6,754, max 88,322 rows per call (S19).

Parity: not bit-exact. int8 activation rounding flips amplify; CPU main 4b8ca9e vs its own 15 Dec trace differs equally (logit rel RMS 0.085 vs GPU 0.079 on window 1).

| S18 | draft trees with sibling leaves, n-gram drafts (offline policy model on recorded top-4 drafts, six prompts, tg128, V1 p10 step costs; policy.py) | model: adaptive 0.5 118.0 tok/s (measured 106.6, so the model reads ~10% high), best tree 121.5 (+3%), best n-gram +1.3%, oracle chain length 146.7. Not built: drafting policy is not the structural limit, the fixed cost per step is |

| # | lever (continued) | result |
|---|---|---|
| S19 | exact argmax from a 5-bit lm_head (326 instead of 500 MiB) + per-row error bound + exact HQ8 rescoring of rows the bound cannot exclude; used for w<=4 | argmax equal at 4088/4088 positions; `consist` 0/24 differ in 8 cases; text equal in every run. Head p10 2.452 -> 1.851 ms (w1), 2.640 -> 2.319 (w3), 2.718 -> 3.187 (w8, so not used). End to end two interleaved blocks, all-run medians (shared GPU, n=6 each): W1 65.7 -> 68.0 and 64.4 -> 71.1, adaptive 89.4 -> 94.8 and 93.6 -> 100.5; quiet n = 0-2 per cell, so the size of the gain is not settled. Kept |
| S20 | re-quantize HQ8 matrices with Hadamard rotation and fitted scales (PPL, 8 windows; gate 7.7317; no change 7.7140; 8-bit round trip of hyper 7.7297, i.e. noise ~0.015) | hyper down 4 bit 7.7728, hyper up 4 bit 7.8992, lm_head 5 bit 7.7820, lm_head 4 bit 7.8143, hyper 6 bit 7.8014. All fail the gate. Rejected. A first run of this probe was invalid (scale search clipped every row) and is discarded |
| S21 | grouped expert dispatch: load each distinct expert once per step | adjacent tokens share 3.84 of 8 experts (w=3: 15.7 distinct of 24), but no gain at any width (w=8 24.97 off, 24.93 on, median ms): the L2 already serves the repeats. Outputs identical. Off by default |
| S22 | activations loaded as 16-byte vectors (QA aligned to 16) | paired medians w1 12.49 -> 12.24, w3 16.53 -> 15.87, w8 25.33 -> 24.16 ms; identical outputs. Kept. V2 (tg128, six prompts, 5 runs, S19 + S22): quiet medians W1 78.35 (n=7), adaptive 113.2 (n=7) |
| S23 | 2-3 bit screening head for drafts (offline recall) | 3 bit keeps the 4-bit winner in its top 8 in 100% of 128 states, 2 bit in 99% (top 32). Draft = 0.79 ms, of which head 0.32; expected gain ~1.5%. Not built |
| S24 | rotary table instead of double pow/sin/cos, 16-byte loads of recurrent state, pending updates and keys | k_attn 0.45 -> ~0.28 ms, k_kv 0.061 -> 0.022 per step; outputs identical. Kept |
| S25 | request the next 64-weight group before computing the current one (all matrix kernels) | p10 w1 11.7 -> 11.3, w3 15.2 -> 14.2, w8 22.9 -> 22.7 ms, two interleaved blocks; two groups ahead no better; no gain in the 5-bit scan (left out). Outputs identical. Kept |
| V3 | tg128, six prompts, S19-S25, 2.40-2.46 GHz, 70-75 C, other jobs present | W1 83.1 tok/s (quiet n=5, 12.03 ms/step). Adaptive MTP over all six prompts, total tokens / total time from per-prompt quiet medians: **118.6** (17 quiet runs) and **119.6** (19 quiet runs); per prompt 113-130; all runs including shared-GPU ones 107-108. 2.026 tok/step, 393/806 drafts accepted, text equals W1. PPL 7.7140, argmax 4088/4088, consist 8/8. An earlier 124.6 from the same engine was ms/step x tok/step of 6 quiet runs that did not cover the prompts evenly; do not quote it |

Clean per-kernel profile, w1 step 12.26 ms before S24-S25: idle between kernels 0.35 ms; heavy kernels near 214-225 GB/s; excess over bytes about 3.3 ms, in latency-bound kernels.
